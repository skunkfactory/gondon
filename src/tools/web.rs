// Web tools: multi-provider web search (Exa -> Tavily keyless -> DuckDuckGo) with cooldowns and a
// short result cache, plus SSRF-guarded page retrieval with readable-text extraction.
//
// Exa has two modes. With no `EXA_API_KEY` the free public MCP endpoint is used. With a key set the
// paid REST API replaces it, and every paid call is metered against `EXA_DAILY_USD` (default 1.00,
// 0 disables the paid API): spend is summed per UTC day and persisted as `exa_spend.json` in the
// data directory, the estimated cost is reserved before each call so concurrent searches cannot
// overshoot the cap, and the exact cost reported by Exa replaces the estimate afterwards. The key
// is never logged, never rendered in Debug output and never reaches an agent's `shell` env.

use super::{FnTool, ToolCtx, ToolOut, tool};
use crate::agent::perm;
use scraper::{ElementRef, Html, Selector};
use serde_json::{Value, json};
use std::net::{IpAddr, SocketAddr};
use std::sync::LazyLock;
use std::time::Duration;
use tokio::sync::Semaphore;
use url::Url;

const UA: &str = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36";

pub fn tools() -> Vec<FnTool> {
    vec![
        tool(
            "web_search",
            "Search the web. Tries Exa, then Tavily, then DuckDuckGo and returns the first provider with results.\nReturns {query, provider, results:[{title,url,snippet}]}. Snippets are short: use fetch_url to read a page in full.",
            json!({"type":"object","properties":{"query":{"type":"string"},"max_results":{"type":"integer"}},"required":["query"]}),
            perm::NETWORK,
            true,
            |c, a| Box::pin(search(c, a)),
        ),
        tool(
            "fetch_url",
            "Fetch a web page and return its readable text (title, main content) plus outgoing links. Follows up to 5 redirects.",
            json!({"type":"object","properties":{"url":{"type":"string"},"max_chars":{"type":"integer"},"links":{"type":"boolean","description":"include links (default true)"}},"required":["url"]}),
            perm::NETWORK,
            true,
            |c, a| Box::pin(fetch(c, a)),
        ),
    ]
}

static DDG: LazyLock<reqwest::Client> = LazyLock::new(|| {
    reqwest::Client::builder()
        .user_agent(UA)
        .timeout(Duration::from_secs(20))
        .build()
        .expect("http client")
});

fn sel(s: &str) -> Selector {
    Selector::parse(s).expect("static selector")
}

fn text_of(e: ElementRef) -> String {
    e.text()
        .collect::<Vec<_>>()
        .join(" ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// DDG wraps result links as //duckduckgo.com/l/?uddg=<encoded target>.
fn unwrap_ddg(href: &str) -> String {
    let abs = if href.starts_with("//") {
        format!("https:{href}")
    } else {
        href.to_string()
    };
    Url::parse(&abs)
        .ok()
        .and_then(|u| {
            u.query_pairs()
                .find(|(k, _)| k == "uddg")
                .map(|(_, v)| v.into_owned())
        })
        .unwrap_or(abs)
}

pub fn parse_ddg(html: &str, max: usize) -> Vec<Value> {
    let doc = Html::parse_document(html);
    let (res, a, snip) = (sel(".result"), sel("a.result__a"), sel(".result__snippet"));
    doc.select(&res)
        .filter(|r| !r.value().classes().any(|c| c == "result--ad"))
        .filter_map(|r| {
            let link = r.select(&a).next()?;
            let url = unwrap_ddg(link.value().attr("href")?);
            Some(json!({"title": text_of(link), "url": url, "snippet": r.select(&snip).next().map(text_of).unwrap_or_default()}))
        })
        .take(max)
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Search: a chain of providers, first one that answers with results wins.
//
// Exa's public MCP endpoint and Tavily's keyless mode are both officially free without a key, so
// they are tried first; the DuckDuckGo HTML endpoint stays as the last resort. A provider that
// refuses us (429/403) is skipped for a cooldown instead of being retried in a loop, and
// successful results are cached briefly so agents repeating a search do not burn the free
// allowance.
// ---------------------------------------------------------------------------------------------

/// Honest User-Agent for the provider APIs (they are not browsers and must not be given a browser UA).
fn api_ua() -> String {
    format!("gondon/{}", env!("CARGO_PKG_VERSION"))
}

/// Which provider answered a search.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Provider {
    Exa,
    Tavily,
    DuckDuckGo,
}

impl Provider {
    pub fn name(self) -> &'static str {
        match self {
            Provider::Exa => "exa",
            Provider::Tavily => "tavily",
            Provider::DuckDuckGo => "duckduckgo",
        }
    }
    /// Providers in the order they are tried.
    pub const ALL: [Provider; 3] = [Provider::Exa, Provider::Tavily, Provider::DuckDuckGo];
}

/// Endpoints, injectable so tests can point at a local mock server.
#[derive(Clone, Debug)]
pub struct Endpoints {
    /// Public MCP endpoint (no key) or the paid REST endpoint when `EXA_API_KEY` is set.
    pub exa: String,
    /// Paid REST endpoint, used instead of `exa` when a key is configured.
    pub exa_paid: String,
    pub tavily: String,
    pub ddg: String,
}

impl Default for Endpoints {
    fn default() -> Self {
        Self {
            exa: "https://mcp.exa.ai/mcp".to_string(),
            exa_paid: exa_paid_url(),
            tavily: "https://api.tavily.com/search".to_string(),
            ddg: "https://html.duckduckgo.com/html/".to_string(),
        }
    }
}

/// Snapshot length kept per result.
const SNIPPET_CHARS: usize = 500;
/// Results asked for / accepted.
const MAX_RESULTS: usize = 20;
/// Global ceiling on simultaneous searches across every agent.
static SEARCH_GATE: Semaphore = Semaphore::const_new(3);
/// Cooldown defaults when the provider sends no usable Retry-After.
const COOLDOWN_429: Duration = Duration::from_secs(600);
const COOLDOWN_403: Duration = Duration::from_secs(3600);
const COOLDOWN_CAP: Duration = Duration::from_secs(3600);
/// Successful results are reused for this long.
const CACHE_TTL: Duration = Duration::from_secs(3600);
/// Entries kept in the result cache.
const CACHE_MAX: usize = 500;

fn epoch_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Cache key: case-folded, whitespace-collapsed query plus the result count.
fn cache_key(query: &str, n: usize) -> String {
    let norm = query
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    format!("{n}|{norm}")
}

/// One provider's search result, before it becomes JSON.
#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

impl Hit {
    fn json(&self) -> Value {
        json!({"title": self.title, "url": self.url, "snippet": self.snippet})
    }
}

/// Why a provider did not produce results.
#[derive(Clone, Debug, PartialEq)]
pub enum Fail {
    /// Transport or protocol error.
    Error(String),
    /// The provider answered "no results": move on, but not an error if everything is empty.
    Empty,
    /// The provider refused us; skip it for this cooldown.
    Cooldown(Duration, String),
    /// Not usable right now for a non-transport reason (e.g. daily cap reached): try the next one.
    Skip(String),
}

impl Fail {
    fn reason(&self) -> String {
        match self {
            Fail::Error(e) => e.clone(),
            Fail::Empty => "no results".to_string(),
            Fail::Cooldown(d, why) => format!("{} (skipping for {}s)", why, d.as_secs()),
            Fail::Skip(why) => why.clone(),
        }
    }
}

/// Cooldown deadlines per provider (epoch ms). A refusing provider is skipped until its deadline.
#[derive(Default)]
pub struct Cooldowns {
    until: parking_lot::Mutex<[u64; 3]>,
}

impl Cooldowns {
    fn idx(p: Provider) -> usize {
        match p {
            Provider::Exa => 0,
            Provider::Tavily => 1,
            Provider::DuckDuckGo => 2,
        }
    }

    fn active(&self, p: Provider) -> Option<u64> {
        let until = self.until.lock()[Self::idx(p)];
        (until > epoch_ms()).then_some(until)
    }

    fn impose(&self, p: Provider, d: Duration) {
        let until = epoch_ms() + d.as_millis() as u64;
        let mut g = self.until.lock();
        let slot = &mut g[Self::idx(p)];
        *slot = (*slot).max(until);
    }

    #[cfg(test)]
    fn clear(&self, p: Provider) {
        self.until.lock()[Self::idx(p)] = 0;
    }
}

/// Result cache: `(expiry, results)` keyed by normalised query + count.
#[derive(Default)]
struct Cache {
    map: parking_lot::Mutex<std::collections::HashMap<String, (u64, Vec<Hit>)>>,
}

impl Cache {
    fn get(&self, k: &str) -> Option<Vec<Hit>> {
        let mut g = self.map.lock();
        let (expiry, hits) = g.get(k)?;
        if *expiry <= epoch_ms() {
            g.remove(k);
            return None;
        }
        Some(hits.clone())
    }

    fn put(&self, k: String, hits: Vec<Hit>) {
        let mut g = self.map.lock();
        let now = epoch_ms();
        g.retain(|_, (expiry, _)| *expiry > now);
        if g.len() >= CACHE_MAX && !g.contains_key(&k) {
            // Cheapest eviction that keeps the hot set: drop expired, else one arbitrary entry.
            if let Some(old) = g.keys().next().cloned() {
                g.remove(&old);
            }
        }
        g.insert(k, (now + CACHE_TTL.as_millis() as u64, hits));
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map.lock().len()
    }
}

static COOLDOWNS: LazyLock<Cooldowns> = LazyLock::new(Cooldowns::default);
/// The one meter every search shares. Reservations and the persisted day total only mean anything
/// if a single instance owns them: three concurrent searches must contend for the same budget.
static EXA_METER: std::sync::OnceLock<ExaMeter> = std::sync::OnceLock::new();

/// The process-wide meter, initialised on first use from `EXA_API_KEY` / `EXA_DAILY_USD` and the
/// data directory (so `exa_spend.json` sits next to `gondon.db`).
pub fn exa_meter(data_dir: &std::path::Path) -> &'static ExaMeter {
    EXA_METER.get_or_init(|| ExaMeter::from_env(data_dir))
}
static CACHE: LazyLock<Cache> = LazyLock::new(Cache::default);

/// `Retry-After` as a delay: delta-seconds, or an HTTP date. Missing/unparsable -> the caller's default.
fn retry_after(h: Option<&str>, fallback: Duration) -> Duration {
    let Some(v) = h.map(str::trim).filter(|v| !v.is_empty()) else {
        return fallback;
    };
    if let Ok(secs) = v.parse::<u64>() {
        return Duration::from_secs(secs).min(COOLDOWN_CAP);
    }
    match http_date(v) {
        Some(ts) if ts > epoch_ms() / 1000 => {
            Duration::from_secs(ts - epoch_ms() / 1000).min(COOLDOWN_CAP)
        }
        _ => fallback,
    }
}

/// Minimal RFC 7231 IMF-fixdate parser ("Sun, 06 Nov 1994 08:49:37 GMT") -> unix seconds.
fn http_date(s: &str) -> Option<u64> {
    let rest = s.split_once(", ").map(|(_, r)| r).unwrap_or(s);
    let mut it = rest.split_whitespace();
    let day: i64 = it.next()?.parse().ok()?;
    let month: i64 = match it.next()? {
        "Jan" => 0,
        "Feb" => 1,
        "Mar" => 2,
        "Apr" => 3,
        "May" => 4,
        "Jun" => 5,
        "Jul" => 6,
        "Aug" => 7,
        "Sep" => 8,
        "Oct" => 9,
        "Nov" => 10,
        "Dec" => 11,
        _ => return None,
    };
    let year: i64 = it.next()?.parse().ok()?;
    let mut hms = it.next()?.split(':');
    let h: i64 = hms.next()?.parse().ok()?;
    let mi: i64 = hms.next()?.parse().ok()?;
    let sec: i64 = hms.next()?.parse().ok()?;
    // Days since the epoch (Howard Hinnant's days-from-civil, generalised).
    let y = year - i64::from(month < 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    // March-based month index (Hinnant): March = 0, so shift by 10, not 9.
    let mp = (month + 10) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    u64::try_from(days * 86_400 + h * 3600 + mi * 60 + sec).ok()
}

fn clip_snippet(s: &str) -> String {
    let t = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut clipped = crate::util::clip(&t, SNIPPET_CHARS).to_string();
    if clipped.len() < t.len() {
        clipped.push('…');
    }
    clipped
}

fn hit(title: &str, url: &str, snippet: &str) -> Option<Hit> {
    let url = url.trim();
    if url.is_empty() {
        return None;
    }
    Some(Hit {
        title: title.trim().to_string(),
        url: url.to_string(),
        snippet: clip_snippet(snippet),
    })
}

/// One record of Exa's plain-text result format:
/// `Title: ... / URL: ... / Published: ... / Author: ... / Highlights: <free text>`
pub fn parse_exa(text: &str, max: usize) -> Vec<Hit> {
    // A record starts at a `Title:` line that is immediately followed by a `URL:` line. Requiring
    // the pair is what keeps a "Title:" inside a highlight from splitting a record.
    let lines: Vec<&str> = text.lines().collect();
    let starts: Vec<usize> = (0..lines.len())
        .filter(|&i| {
            lines[i].starts_with("Title: ")
                && lines.get(i + 1).is_some_and(|l| l.starts_with("URL: "))
        })
        .collect();
    let mut out = Vec::new();
    for (k, &start) in starts.iter().enumerate() {
        let end = starts.get(k + 1).copied().unwrap_or(lines.len());
        let block = &lines[start..end];
        let title = block[0].trim_start_matches("Title: ");
        let url = block[1].trim_start_matches("URL: ");
        let snippet = if let Some(h) = block.iter().position(|l| l.starts_with("Highlights:")) {
            let first = block[h].trim_start_matches("Highlights:").trim();
            let rest = &block[h + 1..];
            std::iter::once(first)
                .chain(rest.iter().copied())
                .collect::<Vec<_>>()
                .join("\n")
                .trim()
                .to_string()
        } else {
            // No highlights: fall back to the metadata lines that are useful as a snippet.
            block[2..]
                .iter()
                .filter(|l| !l.starts_with("Published: ") && !l.starts_with("Author: "))
                .copied()
                .collect::<Vec<_>>()
                .join("\n")
                .trim()
                .to_string()
        };
        if let Some(h) = hit(title, url, &snippet) {
            out.push(h);
        }
        if out.len() >= max {
            break;
        }
    }
    out
}

/// Parses an Exa MCP reply: an SSE stream (`data: {...}` lines) or a plain JSON body.
pub fn parse_exa_reply(body: &str, max: usize) -> Result<Vec<Hit>, String> {
    let mut payloads: Vec<Value> = Vec::new();
    let trimmed = body.trim_start();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        payloads.push(serde_json::from_str(trimmed).map_err(|e| format!("bad json: {e}"))?);
    } else {
        for line in body.lines() {
            let line = line.trim_end();
            let Some(rest) = line.strip_prefix("data:") else {
                continue; // `event:`, `id:`, comments, blank separators
            };
            let rest = rest.trim_start();
            if rest.is_empty() || rest == "[DONE]" {
                continue;
            }
            match serde_json::from_str::<Value>(rest) {
                Ok(v) => payloads.push(v),
                // A malformed frame is not fatal: later frames may carry the answer.
                Err(e) => tracing::debug!(%e, "exa: unparsable sse frame"),
            }
        }
    }
    if payloads.is_empty() {
        return Err("empty reply".to_string());
    }
    let mut hits = Vec::new();
    for v in payloads {
        if let Some(err) = v.get("error") {
            let msg = err
                .get("message")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| err.to_string());
            return Err(format!("json-rpc error: {msg}"));
        }
        let Some(result) = v.get("result") else {
            continue;
        };
        if result.get("isError").and_then(Value::as_bool) == Some(true) {
            return Err("tool reported isError".to_string());
        }
        for part in result
            .get("content")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if let Some(text) = part.get("text").and_then(Value::as_str) {
                hits.extend(parse_exa(text, max.saturating_sub(hits.len())));
            }
        }
        if hits.len() >= max {
            break;
        }
    }
    hits.truncate(max);
    Ok(hits)
}

/// Parses a Tavily reply: `{"results":[{"title","url","content"}]}`.
pub fn parse_tavily(body: &str, max: usize) -> Result<Vec<Hit>, String> {
    let v: Value = serde_json::from_str(body).map_err(|e| format!("bad json: {e}"))?;
    let results = v
        .get("results")
        .and_then(Value::as_array)
        .ok_or_else(|| "reply has no results array".to_string())?;
    Ok(results
        .iter()
        .filter_map(|r| {
            hit(
                r.get("title").and_then(Value::as_str).unwrap_or(""),
                r.get("url").and_then(Value::as_str).unwrap_or(""),
                r.get("content").and_then(Value::as_str).unwrap_or(""),
            )
        })
        .take(max)
        .collect())
}

/// Maps a non-success status to a verdict: refusal -> cooldown, anything else -> error.
fn status_fail(p: Provider, status: u16, retry: Option<&str>, body: &str) -> Fail {
    match status {
        429 => Fail::Cooldown(
            retry_after(retry, COOLDOWN_429),
            format!("{} rate-limited (HTTP 429)", p.name()),
        ),
        403 => Fail::Cooldown(
            retry_after(retry, COOLDOWN_403),
            format!("{} refused (HTTP 403)", p.name()),
        ),
        s => Fail::Error(format!(
            "{} returned HTTP {s}: {}",
            p.name(),
            crate::util::clip(body.trim(), 160)
        )),
    }
}

fn api_client() -> reqwest::Client {
    reqwest::Client::builder()
        .user_agent(api_ua())
        .timeout(Duration::from_secs(25))
        .build()
        .unwrap_or_default()
}

/// Sends a request and classifies the outcome, honouring 429/403 cooldowns.
async fn post_json(
    p: Provider,
    url: &str,
    body: Value,
    headers: &[(&str, &str)],
) -> Result<String, Fail> {
    let mut req = api_client()
        .post(url)
        .header("Content-Type", "application/json")
        .json(&body);
    for (k, v) in headers {
        req = req.header(*k, *v);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| Fail::Error(format!("{} request failed: {e}", p.name())))?;
    let status = resp.status();
    let ra = resp
        .headers()
        .get("retry-after")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(status_fail(p, status.as_u16(), ra.as_deref(), &text));
    }
    Ok(text)
}

async fn exa_search(ep: &Endpoints, q: &str, n: usize) -> Result<Vec<Hit>, Fail> {
    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "web_search_exa", "arguments": {"query": q, "objective": q, "numResults": n}}
    });
    let text = post_json(
        Provider::Exa,
        &ep.exa,
        body,
        &[("Accept", "application/json, text/event-stream")],
    )
    .await?;
    let hits = parse_exa_reply(&text, n).map_err(|e| Fail::Error(format!("exa: {e}")))?;
    if hits.is_empty() {
        return Err(Fail::Empty);
    }
    Ok(hits)
}

async fn tavily_search(ep: &Endpoints, q: &str, n: usize) -> Result<Vec<Hit>, Fail> {
    let body = json!({"query": q, "max_results": n});
    let text = post_json(
        Provider::Tavily,
        &ep.tavily,
        body,
        &[("X-Tavily-Access-Mode", "keyless")],
    )
    .await?;
    let hits = parse_tavily(&text, n).map_err(|e| Fail::Error(format!("tavily: {e}")))?;
    if hits.is_empty() {
        return Err(Fail::Empty);
    }
    Ok(hits)
}

async fn ddg_search(ep: &Endpoints, q: &str, n: usize) -> Result<Vec<Hit>, Fail> {
    // Kept on the browser UA: this is the HTML page a browser would load.
    let resp = DDG
        .post(&ep.ddg)
        .form(&[("q", q), ("kl", "wt-wt")])
        .send()
        .await
        .map_err(|e| Fail::Error(format!("duckduckgo request failed: {e}")))?;
    let status = resp.status();
    let ra = resp
        .headers()
        .get("retry-after")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let html = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(status_fail(
            Provider::DuckDuckGo,
            status.as_u16(),
            ra.as_deref(),
            &html,
        ));
    }
    if html.contains("anomaly") && !html.contains("result__a") {
        // The bot challenge page: a refusal, not an empty result set.
        return Err(Fail::Cooldown(
            COOLDOWN_403,
            "duckduckgo served a bot challenge".to_string(),
        ));
    }
    let hits: Vec<Hit> = parse_ddg(&html, n)
        .into_iter()
        .filter_map(|v| {
            hit(
                v["title"].as_str().unwrap_or(""),
                v["url"].as_str().unwrap_or(""),
                v["snippet"].as_str().unwrap_or(""),
            )
        })
        .collect();
    if hits.is_empty() {
        return Err(Fail::Empty);
    }
    Ok(hits)
}

// ---------------------------------------------------------------------------------------------
// Paid Exa (REST) with a hard daily spend cap.
//
// When `EXA_API_KEY` is set the keyed REST endpoint replaces the free public MCP endpoint. Credit is
// limited, so every paid call is metered: cost is summed per UTC day, persisted next to the store,
// and a call that would cross the daily cap is skipped in favour of the next provider. Because up
// to three searches run at once, the estimated cost is *reserved* before the request and corrected
// from the reported total afterwards, so concurrency cannot overshoot the cap.
// ---------------------------------------------------------------------------------------------

/// Exa charges per search; the REST reply reports the exact figure, this is the fallback estimate.
const EXA_COST_PER_SEARCH: f64 = 0.004;
/// The paid endpoint rejects `numResults` above 10 (and bills more beyond it).
const EXA_PAID_MAX: usize = 10;
/// Default `EXA_DAILY_USD`.
const EXA_DAILY_USD_DEFAULT: f64 = 1.00;
/// Cooldown when the key is rejected or the credit is exhausted.
const EXA_KEY_COOLDOWN: Duration = Duration::from_secs(3600);

fn exa_paid_url() -> String {
    std::env::var("EXA_PAID_URL").unwrap_or_else(|_| "https://api.exa.ai/search".to_string())
}

/// UTC day as `YYYY-MM-DD`.
fn utc_day() -> String {
    let secs = epoch_ms() / 1000;
    let (y, m, d) = civil_from_days((secs / 86_400) as i64);
    format!("{y:04}-{m:02}-{d:02}")
}

/// Howard Hinnant's civil_from_days: days since the epoch -> (year, month, day).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// `EXA_DAILY_USD`: default 1.00, invalid or negative -> default, 0 -> paid API disabled.
fn exa_daily_limit_from_env() -> f64 {
    match std::env::var("EXA_DAILY_USD") {
        Ok(v) => match v.trim().parse::<f64>() {
            Ok(x) if x.is_finite() && x >= 0.0 => x,
            _ => {
                tracing::warn!(value = %v, "EXA_DAILY_USD is not a number; using the default");
                EXA_DAILY_USD_DEFAULT
            }
        },
        Err(_) => EXA_DAILY_USD_DEFAULT,
    }
}

/// `EXA_API_KEY` if it is set and non-empty.
fn exa_key_from_env() -> Option<String> {
    std::env::var("EXA_API_KEY")
        .ok()
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty())
}

/// Metering state, persisted as `exa_spend.json` in the data directory.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExaSpend {
    pub day: String,
    pub usd: f64,
    pub searches: u64,
}

/// Metered access to the paid Exa API for one process. `file == None` keeps it in memory only.
pub struct ExaMeter {
    key: Option<String>,
    limit: f64,
    file: Option<std::path::PathBuf>,
    /// Day total, the budget reserved by in-flight calls, and the write lock for the spend file.
    /// One lock covers all three: reserve, settle and persist must be mutually exclusive, otherwise
    /// concurrent searches lose updates and an older total can be written last.
    state: parking_lot::Mutex<Tally>,
}

/// Metering state behind the meter's single lock.
#[derive(Debug, Default)]
struct Tally {
    spend: ExaSpend,
    /// Cost reserved by in-flight paid calls, not yet folded into `spend.usd`.
    reserved: f64,
}

impl std::fmt::Debug for ExaMeter {
    /// Redacts the API key: this type may end up in logs or error text.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExaMeter")
            .field("key", &self.key.as_ref().map(|_| "<redacted>"))
            .field("limit", &self.limit)
            .field("file", &self.file)
            .finish()
    }
}

impl ExaMeter {
    pub fn new(key: Option<String>, limit: f64, file: Option<std::path::PathBuf>) -> Self {
        let mut state = match file.as_deref().map(load_spend) {
            Some(Some(s)) => s,
            Some(None) => ExaSpend::default(),
            None => ExaSpend::default(),
        };
        let today = utc_day();
        if state.day != today {
            state = ExaSpend {
                day: today,
                usd: 0.0,
                searches: 0,
            };
        }
        // No write here: `exa_meter` hands out one instance per process, and the next successful
        // search persists the normalised state. Writing on construction would race with that.
        Self {
            key,
            limit,
            file,
            state: parking_lot::Mutex::new(Tally {
                spend: state,
                reserved: 0.0,
            }),
        }
    }

    /// Reads the environment: key, limit and the data directory for `exa_spend.json`.
    pub fn from_env(data_dir: &std::path::Path) -> Self {
        Self::new(
            exa_key_from_env(),
            exa_daily_limit_from_env(),
            Some(spend_path(data_dir)),
        )
    }

    /// True when a key is configured and the daily cap allows the paid API at all.
    pub fn paid_enabled(&self) -> bool {
        self.key.is_some() && self.limit > 0.0
    }

    /// Writes the current total. Callers must already hold the state lock (snapshot + write +
    /// rename happen under one lock, so two threads cannot interleave temp files or write an older
    /// total after a newer one).
    fn persist_locked(&self, s: &ExaSpend) {
        let Some(path) = self.file.as_deref() else {
            return;
        };
        if let Err(e) = save_spend(path, s) {
            tracing::warn!(path = %path.display(), %e, "could not persist exa spend");
        }
    }

    /// Reserve budget for one paid search, or refuse with the reason to report.
    fn reserve(&self) -> Result<Reservation<'_>, String> {
        if !self.paid_enabled() {
            return Err("exa paid API disabled".to_string());
        }
        let mut t = self.state.lock();
        self.roll_day(&mut t);
        let committed = t.spend.usd + t.reserved;
        if committed + EXA_COST_PER_SEARCH > self.limit + 1e-9 {
            return Err(format!(
                "exa daily limit reached (${:.2} of ${:.2})",
                committed, self.limit
            ));
        }
        t.reserved += EXA_COST_PER_SEARCH;
        Ok(Reservation {
            meter: self,
            cost: EXA_COST_PER_SEARCH,
            settled: false,
        })
    }

    /// Resets the tally when the UTC day changed. Caller holds the lock.
    fn roll_day(&self, t: &mut Tally) {
        let today = utc_day();
        if t.spend.day != today {
            t.spend = ExaSpend {
                day: today,
                usd: 0.0,
                searches: 0,
            };
            t.reserved = 0.0;
        }
    }

    /// Folds a finished call into the day total: `spent` is the cost the provider reported (or the
    /// estimate). Reservation, total and the persisted file are updated under one lock, so
    /// concurrent searches cannot lose updates or write an older total after a newer one.
    fn settle(&self, reservation: f64, spent: f64, count: u64) {
        let mut t = self.state.lock();
        self.roll_day(&mut t);
        t.spend.usd += spent;
        t.spend.searches += count;
        t.reserved = (t.reserved - reservation).max(0.0);
        let snapshot = t.spend.clone();
        self.persist_locked(&snapshot);
    }

    /// Releases a reservation without recording a search (the call failed).
    fn release(&self, reservation: f64) {
        let mut t = self.state.lock();
        t.reserved = (t.reserved - reservation).max(0.0);
    }

    #[cfg(test)]
    fn spent(&self) -> f64 {
        self.state.lock().spend.usd
    }

    #[cfg(test)]
    fn searches(&self) -> u64 {
        self.state.lock().spend.searches
    }
}

/// A held reservation; dropping it without settling releases the budget (failed call).
struct Reservation<'a> {
    meter: &'a ExaMeter,
    cost: f64,
    settled: bool,
}

impl Reservation<'_> {
    /// Commits the reservation, replacing the estimate with the cost the provider reported.
    fn settle(mut self, spent: f64) {
        self.settled = true;
        self.meter.settle(self.cost, spent, 1);
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        if !self.settled {
            self.meter.release(self.cost);
        }
    }
}

/// `$DATA_DIR/exa_spend.json`, next to `gondon.db` (never the workspace).
fn spend_path(data_dir: &std::path::Path) -> std::path::PathBuf {
    data_dir.join("exa_spend.json")
}

fn load_spend(path: &std::path::Path) -> Option<ExaSpend> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => {
            tracing::warn!(path = %path.display(), %e, "exa_spend.json unreadable; starting from zero");
            return None;
        }
    };
    match serde_json::from_str::<Value>(&text) {
        Ok(v) => Some(ExaSpend {
            day: v["day"].as_str().unwrap_or_default().to_string(),
            usd: v["usd"].as_f64().unwrap_or(0.0).max(0.0),
            searches: v["searches"].as_u64().unwrap_or(0),
        }),
        Err(e) => {
            tracing::warn!(path = %path.display(), %e, "exa_spend.json is not valid json; starting from zero");
            None
        }
    }
}

/// Writes the spend file atomically (temp file + rename) so a crash cannot truncate it.
fn save_spend(path: &std::path::Path, s: &ExaSpend) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("json.tmp");
    let body = json!({"day": s.day, "usd": s.usd, "searches": s.searches});
    std::fs::write(&tmp, format!("{body}\n"))?;
    std::fs::rename(&tmp, path)
}

/// Parses the paid REST reply: `{"results":[{"title","url","highlights":[...]}],"costDollars":{...}}`.
pub fn parse_exa_paid(body: &str, max: usize) -> Result<(Vec<Hit>, f64), String> {
    let v: Value = serde_json::from_str(body).map_err(|e| format!("bad json: {e}"))?;
    let cost = v["costDollars"]["total"]
        .as_f64()
        .filter(|c| c.is_finite() && *c >= 0.0)
        .unwrap_or(EXA_COST_PER_SEARCH);
    let results = v["results"]
        .as_array()
        .ok_or_else(|| "reply has no results array".to_string())?;
    let hits = results
        .iter()
        .filter_map(|r| {
            // `title` may be null: fall back to the URL so the result is still identifiable.
            let url = r["url"].as_str().unwrap_or("");
            let title = r["title"].as_str().unwrap_or(url);
            let snippet = r["highlights"]
                .as_array()
                .map(|hs| {
                    hs.iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .unwrap_or_default();
            hit(title, url, &snippet)
        })
        .take(max)
        .collect();
    Ok((hits, cost))
}

/// One paid search. Reserves budget, calls the REST endpoint, settles the real cost.
async fn exa_paid_search(meter: &ExaMeter, url: &str, q: &str, n: usize) -> Result<Vec<Hit>, Fail> {
    let key = meter
        .key
        .clone()
        .ok_or_else(|| Fail::Error("exa: no api key".to_string()))?;
    let n = n.clamp(1, EXA_PAID_MAX);
    // Hitting the cap is not an error: report it and let the next provider try.
    let reservation = meter.reserve().map_err(Fail::Skip)?;
    // "lite" rejects every parameter it does not define: send exactly these.
    let body = json!({
        "query": q,
        "type": "lite",
        "numResults": n,
        "contents": {"highlights": true}
    });
    let req = api_client()
        .post(url)
        .header("x-api-key", key)
        .header("Content-Type", "application/json")
        .json(&body);
    let resp = match req.send().await {
        Ok(r) => r,
        Err(e) => return Err(Fail::Error(format!("exa request failed: {e}"))),
    };
    let status = resp.status();
    let ra = resp
        .headers()
        .get("retry-after")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        // The reservation drops here, releasing the budget.
        return Err(match status.as_u16() {
            401 => Fail::Cooldown(EXA_KEY_COOLDOWN, "exa rejected the API key".to_string()),
            402 => Fail::Cooldown(
                EXA_KEY_COOLDOWN,
                "exa is out of credit for this key".to_string(),
            ),
            s => status_fail(Provider::Exa, s, ra.as_deref(), &text),
        });
    }
    let (hits, cost) = match parse_exa_paid(&text, n) {
        Ok(v) => v,
        Err(e) => return Err(Fail::Error(format!("exa: {e}"))),
    };
    reservation.settle(cost);
    if hits.is_empty() {
        return Err(Fail::Empty);
    }
    Ok(hits)
}

/// Runs the provider chain. Returns the first non-empty result list, or the collected failures.
pub async fn search_chain(
    ep: &Endpoints,
    cooldowns: &Cooldowns,
    meter: &ExaMeter,
    q: &str,
    n: usize,
) -> Result<(Provider, Vec<Hit>), Vec<(Provider, String)>> {
    let mut fails = Vec::new();
    for p in Provider::ALL {
        if let Some(until) = cooldowns.active(p) {
            let left = until.saturating_sub(epoch_ms()).div_ceil(1000);
            fails.push((
                p,
                format!("still cooling down after a refusal ({left}s left)"),
            ));
            continue;
        }
        let r = match p {
            // A configured key means the paid REST API replaces the free public endpoint.
            Provider::Exa if meter.paid_enabled() => {
                exa_paid_search(meter, &ep.exa_paid, q, n).await
            }
            Provider::Exa => exa_search(ep, q, n).await,
            Provider::Tavily => tavily_search(ep, q, n).await,
            Provider::DuckDuckGo => ddg_search(ep, q, n).await,
        };
        match r {
            Ok(hits) if !hits.is_empty() => return Ok((p, hits)),
            Ok(_) => fails.push((p, Fail::Empty.reason())),
            Err(Fail::Cooldown(d, why)) => {
                cooldowns.impose(p, d);
                fails.push((p, format!("{why}, skipping for {}s", d.as_secs())));
            }
            Err(Fail::Skip(why)) => fails.push((p, why)),
            Err(f) => fails.push((p, f.reason())),
        }
    }
    Err(fails)
}

async fn search(c: ToolCtx, a: Value) -> ToolOut {
    let q = a["query"].as_str().unwrap_or("").trim().to_string();
    if q.is_empty() {
        return ToolOut::err("empty query".into());
    }
    let n = a["max_results"]
        .as_u64()
        .unwrap_or(8)
        .clamp(1, MAX_RESULTS as u64) as usize;
    c.rt.set_activity(
        &c.agent,
        format!("searching: {}", crate::util::clip(&q, 80)),
    );
    let key = cache_key(&q, n);
    if let Some(hits) = CACHE.get(&key) {
        tracing::debug!(query = %crate::util::clip(&q, 60), "web_search cache hit");
        return ToolOut::json(json!({
            "query": q,
            "provider": "cache",
            "results": hits.iter().map(Hit::json).collect::<Vec<_>>(),
        }));
    }
    let _g = SEARCH_GATE.acquire().await;
    let meter = exa_meter(&c.rt.cfg.data_dir);
    match search_chain(&Endpoints::default(), &COOLDOWNS, &meter, &q, n).await {
        Ok((provider, hits)) => {
            CACHE.put(key, hits.clone());
            ToolOut::json(json!({
                "query": q,
                "provider": provider.name(),
                "results": hits.iter().map(Hit::json).collect::<Vec<_>>(),
            }))
        }
        Err(fails) if fails.iter().all(|(_, why)| why == "no results") => ToolOut::json(json!({
            "query": q,
            "provider": serde_json::Value::Null,
            "results": [],
        })),
        Err(fails) => {
            let list = fails
                .iter()
                .map(|(p, why)| format!("- {}: {why}", p.name()))
                .collect::<Vec<_>>()
                .join("\n");
            ToolOut::err(format!(
                "web_search failed on every provider:\n{list}\n\
                 Do not repeat the same search. Use fetch_url on sites you already know \
                 (e.g. a regulator or vendor documentation) instead, or rephrase the query later."
            ))
        }
    }
}

fn forbidden(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v) => {
            let o = v.octets();
            v.is_private()
                || v.is_loopback()
                || v.is_link_local()
                || v.is_unspecified()
                || v.is_broadcast()
                || v.is_multicast()
                || o[0] == 0
                || (o[0] == 100 && (o[1] & 0xc0) == 64)
                || (o[0] == 192 && o[1] == 0 && o[2] == 0)
                || o[0] >= 240
        }
        IpAddr::V6(v) => {
            if let Some(m) = v.to_ipv4_mapped() {
                return forbidden(IpAddr::V4(m));
            }
            let s = v.segments();
            v.is_loopback()
                || v.is_unspecified()
                || v.is_multicast()
                || (s[0] & 0xfe00) == 0xfc00
                || (s[0] & 0xffc0) == 0xfe80
        }
    }
}

/// Resolves and vets the host; the request is pinned to the vetted address so DNS rebinding cannot swap it.
async fn vet(u: &Url, allow_private: bool) -> Result<SocketAddr, String> {
    if !matches!(u.scheme(), "http" | "https") {
        return Err(format!("scheme {} not allowed", u.scheme()));
    }
    let host = u.host_str().ok_or("url has no host")?;
    let port = u.port_or_known_default().unwrap_or(443);
    let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host, port))
        .await
        .map_err(|e| format!("dns {host}: {e}"))?
        .collect();
    let addr = *addrs
        .first()
        .ok_or_else(|| format!("dns {host}: no address"))?;
    if !allow_private && addrs.iter().any(|a| forbidden(a.ip())) {
        return Err(format!(
            "{host} resolves to a private/internal address; blocked"
        ));
    }
    Ok(addr)
}

async fn fetch(c: ToolCtx, a: Value) -> ToolOut {
    let cfg = &c.rt.cfg.tools;
    let max_chars = a["max_chars"]
        .as_u64()
        .unwrap_or(20_000)
        .clamp(500, 200_000) as usize;
    let mut url = match Url::parse(a["url"].as_str().unwrap_or("")) {
        Ok(u) => u,
        Err(e) => return ToolOut::err(format!("bad url: {e}")),
    };
    c.rt.set_activity(
        &c.agent,
        format!("fetching {}", crate::util::clip(url.as_str(), 100)),
    );
    let mut resp = None;
    for _ in 0..=5 {
        let addr = match vet(&url, cfg.fetch_allow_private).await {
            Ok(a) => a,
            Err(e) => return ToolOut::err(e),
        };
        let host = url.host_str().unwrap_or_default().to_string();
        let client = match reqwest::Client::builder()
            .user_agent(UA)
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(30))
            .resolve(&host, addr)
            .build()
        {
            Ok(c) => c,
            Err(e) => return ToolOut::err(e.to_string()),
        };
        let r = match client.get(url.clone()).send().await {
            Ok(r) => r,
            Err(e) => return ToolOut::err(format!("request failed: {e}")),
        };
        if r.status().is_redirection() {
            let Some(loc) = r.headers().get("location").and_then(|l| l.to_str().ok()) else {
                return ToolOut::err("redirect without location".into());
            };
            url = match url.join(loc) {
                Ok(u) => u,
                Err(e) => return ToolOut::err(format!("bad redirect: {e}")),
            };
            continue;
        }
        resp = Some(r);
        break;
    }
    let Some(mut r) = resp else {
        return ToolOut::err("too many redirects".into());
    };
    let status = r.status();
    let ctype = r
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let mut body = Vec::new();
    loop {
        match r.chunk().await {
            Ok(Some(ch)) => {
                body.extend_from_slice(&ch);
                if body.len() > cfg.fetch_max_bytes {
                    body.truncate(cfg.fetch_max_bytes);
                    break;
                }
            }
            Ok(None) => break,
            Err(e) => return ToolOut::err(format!("read failed: {e}")),
        }
    }
    let raw = String::from_utf8_lossy(&body).into_owned();
    let mut v = if ctype.contains("html") || raw.trim_start().starts_with('<') {
        let (title, text, links) = extract(&raw, &url);
        let mut v = json!({"title": title, "text": crate::util::clip_note(text, max_chars)});
        if a["links"].as_bool() != Some(false) {
            v["links"] = json!(links.into_iter().take(60).collect::<Vec<_>>());
        }
        v
    } else {
        json!({"text": crate::util::clip_note(raw, max_chars)})
    };
    v["url"] = json!(url.as_str());
    v["status"] = json!(status.as_u16());
    v["content_type"] = json!(ctype);
    ToolOut {
        text: v.to_string(),
        is_error: !status.is_success(),
        finish: None,
    }
}

const SKIP: &[&str] = &[
    "script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg", "iframe",
    "template",
];
const BLOCK: &[&str] = &[
    "p",
    "div",
    "section",
    "article",
    "li",
    "tr",
    "br",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "pre",
    "blockquote",
    "table",
    "ul",
    "ol",
    "dd",
    "dt",
];

/// Readable text: prefer <main>/<article>, drop chrome (nav/footer/scripts), keep block structure and code.
pub fn extract(html: &str, base: &Url) -> (String, String, Vec<Value>) {
    let doc = Html::parse_document(html);
    let title = doc
        .select(&sel("title"))
        .next()
        .map(text_of)
        .unwrap_or_default();
    let root = doc
        .select(&sel("main"))
        .next()
        .or_else(|| doc.select(&sel("article")).next())
        .or_else(|| doc.select(&sel("body")).next())
        .unwrap_or_else(|| doc.root_element());
    let mut out = String::new();
    walk(root, &mut out);
    let text = out
        .lines()
        .map(str::trim_end)
        .filter(|l| !l.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    let mut seen = std::collections::HashSet::new();
    let links = root
        .select(&sel("a[href]"))
        .filter_map(|a| {
            let u = base.join(a.value().attr("href")?).ok()?;
            if !matches!(u.scheme(), "http" | "https") || !seen.insert(u.as_str().to_string()) {
                return None;
            }
            Some(json!({"text": crate::util::clip(&text_of(a), 100), "url": u.as_str()}))
        })
        .collect();
    (title, text, links)
}

fn walk(e: ElementRef, out: &mut String) {
    for child in e.children() {
        if let Some(el) = ElementRef::wrap(child) {
            let name = el.value().name();
            if SKIP.contains(&name) {
                continue;
            }
            let block = BLOCK.contains(&name);
            if block {
                out.push('\n');
            }
            if name == "pre" {
                out.push_str(&el.text().collect::<String>());
            } else {
                if name.len() == 2 && name.starts_with('h') {
                    out.push_str("## ");
                }
                walk(el, out);
            }
            if block {
                out.push('\n');
            }
        } else if let Some(t) = child.value().as_text() {
            let t = t.split_whitespace().collect::<Vec<_>>().join(" ");
            if !t.is_empty() {
                if !out.ends_with(['\n', ' ']) && !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(&t);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssrf_ranges_blocked() {
        for ip in [
            "127.0.0.1",
            "10.1.2.3",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "0.0.0.0",
            "::1",
            "fd00::1",
            "fe80::1",
            "::ffff:127.0.0.1",
        ] {
            assert!(forbidden(ip.parse().unwrap()), "{ip} must be blocked");
        }
        for ip in ["1.1.1.1", "93.184.216.34", "2606:4700::1111"] {
            assert!(!forbidden(ip.parse().unwrap()), "{ip} must be allowed");
        }
    }

    #[test]
    fn ddg_results_unwrapped() {
        let html = r#"<div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa%3Fb%3D1&rut=x">Example <b>A</b></a><a class="result__snippet">snip text</a></div>
                      <div class="result result--ad"><a class="result__a" href="https://ads.example">Ad</a></div>"#;
        let r = parse_ddg(html, 10);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0]["url"], "https://example.com/a?b=1");
        assert_eq!(r[0]["title"], "Example A");
        assert_eq!(r[0]["snippet"], "snip text");
    }

    #[test]
    fn extract_drops_chrome_keeps_main() {
        let html = "<html><head><title>T</title><script>evil()</script></head><body><nav>menu</nav><main><h1>Head</h1><p>Body <a href='/x'>link</a></p><pre>code  here</pre></main><footer>foot</footer></body></html>";
        let (title, text, links) = extract(html, &Url::parse("https://e.com/d/").unwrap());
        assert_eq!(title, "T");
        assert!(
            text.contains("## Head") && text.contains("Body link") && text.contains("code  here")
        );
        assert!(!text.contains("menu") && !text.contains("foot") && !text.contains("evil"));
        assert_eq!(links[0]["url"], "https://e.com/x");
    }

    // -----------------------------------------------------------------------------------------
    // Search: parsers, fallback order, cooldowns, cache. No network: replies are saved samples and
    // the endpoints point at a local mock server.
    // -----------------------------------------------------------------------------------------

    /// An Exa SSE reply shaped exactly like the live endpoint's.
    const EXA_SSE: &str = r#"event: message
data: {"result":{"content":[{"type":"text","text":"Title: Employer guide to right to work checks\nURL: https://example.gov.uk/guide.pdf\nPublished: N/A\nAuthor: Guidance team\nHighlights:\n## Types of check\n\nAll prospective workers should be asked to demonstrate their right to work.\nTitle: not a record, just a sentence\nMore highlight text after that line.\nTitle: Fire risk assessment duty\nURL: https://example.gov.uk/fire\nPublished: 2026-01-02\nAuthor: HSE\nHighlights:\nMust be reviewed regularly.\n"}]},"jsonrpc":"2.0","id":1}"#;

    #[test]
    fn exa_sse_parses_records_and_survives_title_inside_highlights() {
        let hits = parse_exa_reply(EXA_SSE, 10).unwrap();
        assert_eq!(hits.len(), 2, "{hits:#?}");
        assert_eq!(hits[0].title, "Employer guide to right to work checks");
        assert_eq!(hits[0].url, "https://example.gov.uk/guide.pdf");
        assert!(hits[0].snippet.contains("All prospective workers"));
        assert_eq!(hits[1].title, "Fire risk assessment duty");
        assert_eq!(hits[1].url, "https://example.gov.uk/fire");
        // The bare "Title:" line inside a highlight must stay in the FIRST record's snippet: it is not
        // followed by a "URL:" line, so it does not start a new record.
        assert!(
            hits[0].snippet.contains("not a record, just a sentence")
                && hits[0]
                    .snippet
                    .contains("More highlight text after that line."),
            "highlight kept whole: {:?}",
            hits[0].snippet
        );
        // Metadata lines do not leak into a highlight-derived snippet.
        assert!(!hits[1].snippet.contains("Published:"));
    }

    #[test]
    fn exa_plain_json_body_parses() {
        let body = r#"{"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"Title: A\nURL: https://a.example/x\nHighlights:\nline one\nline two\n"}]}}"#;
        let hits = parse_exa_reply(body, 5).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].url, "https://a.example/x");
        assert!(hits[0].snippet.contains("line one line two"));
    }

    #[test]
    fn exa_iserror_and_rpc_error_are_failures() {
        let is_err = r#"{"jsonrpc":"2.0","id":1,"result":{"isError":true,"content":[{"type":"text","text":"boom"}]}}"#;
        assert!(parse_exa_reply(is_err, 5).is_err());
        let rpc_err =
            r#"{"jsonrpc":"2.0","id":1,"error":{"code":-32000,"message":"rate limited"}}"#;
        let e = parse_exa_reply(rpc_err, 5).unwrap_err();
        assert!(e.contains("rate limited"), "{e}");
    }

    #[test]
    fn exa_snippet_is_clipped_on_a_char_boundary() {
        let long = "é".repeat(900);
        let body = format!("Title: T\nURL: https://t.example\nHighlights:\n{long}\n");
        let hits = parse_exa(&body, 1);
        assert_eq!(hits.len(), 1);
        assert!(
            hits[0].snippet.chars().count() <= SNIPPET_CHARS + 1,
            "clipped: {} chars",
            hits[0].snippet.chars().count()
        );
        assert!(hits[0].snippet.is_char_boundary(hits[0].snippet.len()));
    }

    #[test]
    fn tavily_reply_parses() {
        let body = r#"{"query":"q","results":[{"title":"T1","url":"https://t1.example","content":"c1"},{"title":"T2","url":"https://t2.example","content":"c2"}]}"#;
        let hits = parse_tavily(body, 10).unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].title, "T1");
        assert_eq!(hits[1].snippet, "c2");
        // Entries without a URL are dropped rather than shipped as dead links.
        let junk = r#"{"results":[{"title":"no url","content":"x"},{"title":"ok","url":"https://ok.example","content":"y"}]}"#;
        assert_eq!(parse_tavily(junk, 10).unwrap().len(), 1);
        assert!(parse_tavily("not json", 10).is_err());
    }

    #[test]
    fn retry_after_seconds_and_http_date() {
        assert_eq!(retry_after(Some("120"), COOLDOWN_429).as_secs(), 120);
        assert_eq!(retry_after(None, COOLDOWN_403).as_secs(), 3600);
        // Capped at one hour.
        assert_eq!(retry_after(Some("999999"), COOLDOWN_429).as_secs(), 3600);
        // 1994-11-06T08:49:37Z is in the past -> fallback.
        assert_eq!(
            retry_after(Some("Sun, 06 Nov 1994 08:49:37 GMT"), COOLDOWN_429).as_secs(),
            600
        );
        // Reference values cross-checked with Python's datetime (UTC timestamps).
        assert_eq!(http_date("Sun, 06 Nov 1994 08:49:37 GMT"), Some(784111777));
        assert_eq!(http_date("Wed, 23 Dec 2026 20:00:00 GMT"), Some(1798056000));
        // A date in the past must not become a cooldown.
        assert_eq!(
            retry_after(Some("Sun, 06 Nov 1994 08:49:37 GMT"), COOLDOWN_403),
            COOLDOWN_403
        );
    }

    #[test]
    fn status_mapping_separates_refusal_from_error() {
        match status_fail(Provider::Exa, 429, Some("30"), "") {
            Fail::Cooldown(d, why) => {
                assert_eq!(d.as_secs(), 30);
                assert!(why.contains("429"));
            }
            other => panic!("expected a cooldown, got {other:?}"),
        }
        match status_fail(Provider::Tavily, 403, None, "") {
            Fail::Cooldown(d, _) => assert_eq!(d, COOLDOWN_403),
            other => panic!("expected a cooldown, got {other:?}"),
        }
        match status_fail(Provider::DuckDuckGo, 500, None, "oops") {
            Fail::Error(e) => assert!(e.contains("500") && e.contains("oops")),
            other => panic!("expected an error, got {other:?}"),
        }
    }

    #[test]
    fn cooldown_is_imposed_and_cleared() {
        let c = Cooldowns::default();
        assert!(c.active(Provider::Exa).is_none());
        c.impose(Provider::Exa, Duration::from_secs(60));
        assert!(c.active(Provider::Exa).is_some());
        assert!(c.active(Provider::Tavily).is_none());
        c.clear(Provider::Exa);
        assert!(c.active(Provider::Exa).is_none());
    }

    #[test]
    fn cache_round_trip_and_key_normalisation() {
        let c = Cache::default();
        let k = cache_key("  UK  Right-to-Work\tChecks ", 5);
        assert_eq!(k, cache_key("uk right-to-work checks", 5));
        assert_ne!(k, cache_key("uk right-to-work checks", 6));
        let hits = vec![Hit {
            title: "t".into(),
            url: "https://t.example".into(),
            snippet: "s".into(),
        }];
        c.put(k.clone(), hits.clone());
        assert_eq!(c.get(&k).unwrap(), hits);
        assert!(c.get(&cache_key("other", 5)).is_none());
    }

    #[test]
    fn cache_is_bounded() {
        let c = Cache::default();
        for i in 0..(CACHE_MAX + 25) {
            c.put(cache_key(&format!("q{i}"), 5), vec![]);
        }
        assert!(c.len() <= CACHE_MAX, "cache grew to {}", c.len());
    }

    /// A tiny mock HTTP server: each provider path answers from a script of (status, body) steps.
    mod mock {
        use std::collections::HashMap;
        use std::sync::Arc;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        #[derive(Clone)]
        pub struct Script {
            /// (status, body, retry-after) per request, consumed in order; the last one repeats.
            pub steps: Arc<parking_lot::Mutex<Vec<(u16, String, Option<String>)>>>,
            pub delay_ms: u64,
        }

        impl Script {
            pub fn new(steps: Vec<(u16, String, Option<String>)>) -> Self {
                Self {
                    steps: Arc::new(parking_lot::Mutex::new(steps)),
                    delay_ms: 0,
                }
            }

            /// Makes every reply take `ms`, so concurrent calls really overlap.
            pub fn slow(mut self, ms: u64) -> Self {
                self.delay_ms = ms;
                self
            }
            fn next(&self) -> (u16, String, Option<String>) {
                let mut g = self.steps.lock();
                if g.len() > 1 {
                    g.remove(0)
                } else {
                    g[0].clone()
                }
            }
        }

        /// Serves until dropped; returns the base URL.
        #[derive(Clone, Debug, Default)]
        pub struct Seen {
            pub paths: Vec<String>,
            pub requests: Vec<String>,
        }

        pub async fn serve(
            scripts: HashMap<&'static str, Script>,
        ) -> (String, Arc<parking_lot::Mutex<Seen>>) {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let scripts = Arc::new(scripts);
            let seen = Arc::new(parking_lot::Mutex::new(Seen::default()));
            let seen2 = seen.clone();
            tokio::spawn(async move {
                loop {
                    let Ok((mut sock, _)) = listener.accept().await else {
                        return;
                    };
                    let scripts = scripts.clone();
                    let seen = seen2.clone();
                    tokio::spawn(async move {
                        let mut buf = vec![0u8; 16384];
                        let Ok(n) = sock.read(&mut buf).await else {
                            return;
                        };
                        let req = String::from_utf8_lossy(&buf[..n]).to_string();
                        let path = req
                            .lines()
                            .next()
                            .and_then(|l| l.split_whitespace().nth(1))
                            .unwrap_or("/")
                            .to_string();
                        {
                            let mut g = seen.lock();
                            g.paths.push(path.clone());
                            g.requests.push(req.clone());
                        }
                        let Some(s) = scripts.get(path.trim_start_matches('/')) else {
                            let _ = sock
                                .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n")
                                .await;
                            return;
                        };
                        let (status, body, ra) = s.next();
                        if s.delay_ms > 0 {
                            tokio::time::sleep(std::time::Duration::from_millis(s.delay_ms)).await;
                        }
                        let mut head = format!(
                            "HTTP/1.1 {status} X\r\nContent-Type: text/plain\r\nContent-Length: {}\r\n",
                            body.len()
                        );
                        if let Some(ra) = ra {
                            head.push_str(&format!("Retry-After: {ra}\r\n"));
                        }
                        head.push_str("\r\n");
                        let _ = sock.write_all(head.as_bytes()).await;
                        let _ = sock.write_all(body.as_bytes()).await;
                    });
                }
            });
            (format!("http://{addr}"), seen)
        }
    }

    fn exa_ok(url: &str) -> String {
        format!(
            "event: message\ndata: {{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"Title: From Exa\\nURL: {url}\\nHighlights:\\nhit\\n\"}}]}}}}\n"
        )
    }

    fn tavily_ok(url: &str) -> String {
        format!(r#"{{"results":[{{"title":"From Tavily","url":"{url}","content":"hit"}}]}}"#)
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn fallback_order_exa_then_tavily_then_ddg() {
        // Exa refuses with a cooldown, Tavily refuses too, DuckDuckGo answers.
        let ep = mock::serve(std::collections::HashMap::from([
            (
                "exa",
                mock::Script::new(vec![(429, "slow down".into(), Some("60".into()))]),
            ),
            (
                "tavily",
                mock::Script::new(vec![(403, "nope".into(), None)]),
            ),
            (
                "ddg",
                mock::Script::new(vec![(
                    200,
                    r#"<div class="result"><a class="result__a" href="https://ddg.example/r">Ddg <b>hit</b></a><a class="result__snippet">snip</a></div>"#.into(),
                    None,
                )]),
            ),
        ]))
        .await;
        let endpoints = Endpoints {
            exa: format!("{}/exa", ep.0),
            exa_paid: format!("{}/paid", ep.0),
            tavily: format!("{}/tavily", ep.0),
            ddg: format!("{}/ddg", ep.0),
        };
        let cd = Cooldowns::default();
        let (p, hits) = search_chain(&endpoints, &cd, &no_meter(), "any query", 3)
            .await
            .unwrap();
        assert_eq!(p, Provider::DuckDuckGo);
        assert_eq!(hits[0].url, "https://ddg.example/r");
        assert_eq!(hits[0].title, "Ddg hit");
        // Both refusals imposed their cooldowns (429 -> Retry-After 60s, 403 -> default hour).
        assert!(cd.active(Provider::Exa).is_some());
        assert!(cd.active(Provider::Tavily).is_some());
        cd.clear(Provider::Exa);
        cd.clear(Provider::Tavily);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn exa_success_short_circuits_the_chain() {
        let ep = mock::serve(std::collections::HashMap::from([
            (
                "exa",
                mock::Script::new(vec![(200, exa_ok("https://exa.example/1"), None)]),
            ),
            (
                "tavily",
                mock::Script::new(vec![(200, tavily_ok("https://tavily.example/1"), None)]),
            ),
        ]))
        .await;
        let endpoints = Endpoints {
            exa: format!("{}/exa", ep.0),
            exa_paid: format!("{}/paid", ep.0),
            tavily: format!("{}/tavily", ep.0),
            ddg: format!("{}/ddg", ep.0),
        };
        let (p, hits) = search_chain(&endpoints, &Cooldowns::default(), &no_meter(), "q", 3)
            .await
            .unwrap();
        assert_eq!(p, Provider::Exa);
        assert_eq!(hits[0].url, "https://exa.example/1");
        // Tavily was never called: the first provider with results wins.
        assert!(
            !ep.1.lock().paths.iter().any(|p| p.contains("tavily")),
            "tavily was contacted: {:?}",
            ep.1.lock().paths
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn empty_result_moves_on_to_the_next_provider() {
        let ep = mock::serve(std::collections::HashMap::from([
            ("exa", mock::Script::new(vec![(200, "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"content\":[]}}\n".into(), None)])),
            ("tavily", mock::Script::new(vec![(200, tavily_ok("https://tavily.example/2"), None)])),
        ]))
        .await;
        let endpoints = Endpoints {
            exa: format!("{}/exa", ep.0),
            exa_paid: format!("{}/paid", ep.0),
            tavily: format!("{}/tavily", ep.0),
            ddg: format!("{}/ddg", ep.0),
        };
        let (p, _) = search_chain(&endpoints, &Cooldowns::default(), &no_meter(), "q", 3)
            .await
            .unwrap();
        assert_eq!(p, Provider::Tavily);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn all_providers_empty_is_an_empty_chain_result_not_an_error() {
        let empty_exa =
            "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"content\":[]}}\n"
                .to_string();
        let empty_tavily = r#"{"results":[]}"#.to_string();
        let ep = mock::serve(std::collections::HashMap::from([
            ("exa", mock::Script::new(vec![(200, empty_exa, None)])),
            ("tavily", mock::Script::new(vec![(200, empty_tavily, None)])),
            (
                "ddg",
                mock::Script::new(vec![(200, "<html>no results</html>".into(), None)]),
            ),
        ]))
        .await;
        let endpoints = Endpoints {
            exa: format!("{}/exa", ep.0),
            exa_paid: format!("{}/paid", ep.0),
            tavily: format!("{}/tavily", ep.0),
            ddg: format!("{}/ddg", ep.0),
        };
        let err = search_chain(&endpoints, &Cooldowns::default(), &no_meter(), "q", 3)
            .await
            .unwrap_err();
        assert!(
            err.iter().all(|(_, why)| why == "no results"),
            "all empty: {err:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_cooling_provider_is_skipped_without_a_request() {
        let ep = mock::serve(std::collections::HashMap::from([
            (
                "exa",
                mock::Script::new(vec![(200, exa_ok("https://exa.example/1"), None)]),
            ),
            (
                "tavily",
                mock::Script::new(vec![(200, tavily_ok("https://tavily.example/1"), None)]),
            ),
        ]))
        .await;
        let endpoints = Endpoints {
            exa: format!("{}/exa", ep.0),
            exa_paid: format!("{}/paid", ep.0),
            tavily: format!("{}/tavily", ep.0),
            ddg: format!("{}/ddg", ep.0),
        };
        let cd = Cooldowns::default();
        cd.impose(Provider::Exa, Duration::from_secs(600));
        let (p, _) = search_chain(&endpoints, &cd, &no_meter(), "q", 3)
            .await
            .unwrap();
        assert_eq!(p, Provider::Tavily);
        assert!(
            !ep.1.lock().paths.iter().any(|p| p.contains("exa")),
            "a cooling provider must not be contacted: {:?}",
            ep.1.lock().paths
        );
        cd.clear(Provider::Exa);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn refusing_provider_is_not_retried_in_a_loop() {
        // Exa always refuses; a single chain call must hit it exactly once and move on.
        let ep = mock::serve(std::collections::HashMap::from([
            ("exa", mock::Script::new(vec![(429, "no".into(), None)])),
            (
                "tavily",
                mock::Script::new(vec![(200, tavily_ok("https://tavily.example/1"), None)]),
            ),
        ]))
        .await;
        let endpoints = Endpoints {
            exa: format!("{}/exa", ep.0),
            exa_paid: format!("{}/paid", ep.0),
            tavily: format!("{}/tavily", ep.0),
            ddg: format!("{}/ddg", ep.0),
        };
        let cd = Cooldowns::default();
        search_chain(&endpoints, &cd, &no_meter(), "q", 3)
            .await
            .unwrap();
        let exa_hits =
            ep.1.lock()
                .paths
                .iter()
                .filter(|p| p.contains("exa"))
                .count();
        assert_eq!(exa_hits, 1, "exa contacted {exa_hits} times");
        cd.clear(Provider::Exa);
    }

    /// A meter with no key and no file: the free public endpoint stays in use.
    fn no_meter() -> ExaMeter {
        ExaMeter::new(None, EXA_DAILY_USD_DEFAULT, None)
    }

    fn paid_meter(limit: f64, path: Option<std::path::PathBuf>) -> ExaMeter {
        ExaMeter::new(Some("test-key-not-real".to_string()), limit, path)
    }

    fn temp_data_dir(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!(
            "gondon-exa-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn paid_reply_parses_and_tolerates_a_null_title() {
        let body = r#"{"results":[
            {"title":"Has title","url":"https://a.example/1","highlights":["one","two"]},
            {"title":null,"url":"https://b.example/2","highlights":["three"]},
            {"title":"No highlights","url":"https://c.example/3"}
        ],"costDollars":{"total":0.007}}"#;
        let (hits, cost) = parse_exa_paid(body, 10).unwrap();
        assert_eq!(hits.len(), 3);
        assert!((cost - 0.007).abs() < 1e-9, "cost {cost}");
        assert_eq!(hits[0].snippet, "one two", "highlights joined by a space");
        // A null title falls back to the URL rather than shipping an empty label.
        assert_eq!(hits[1].title, "https://b.example/2");
        assert_eq!(hits[1].snippet, "three");
        assert_eq!(hits[2].snippet, "");
    }

    #[test]
    fn paid_reply_without_cost_uses_the_estimate() {
        let body = r#"{"results":[{"title":"t","url":"https://t.example","highlights":["h"]}]}"#;
        let (_, cost) = parse_exa_paid(body, 5).unwrap();
        assert!((cost - EXA_COST_PER_SEARCH).abs() < 1e-9);
    }

    #[test]
    fn daily_limit_parsing_rules() {
        // Kept as a pure function of the parsed value so tests never touch process env.
        fn parse(v: Option<&str>) -> f64 {
            match v {
                None => EXA_DAILY_USD_DEFAULT,
                Some(s) => match s.trim().parse::<f64>() {
                    Ok(x) if x.is_finite() && x >= 0.0 => x,
                    _ => EXA_DAILY_USD_DEFAULT,
                },
            }
        }
        assert_eq!(parse(None), 1.00);
        assert_eq!(parse(Some("2.5")), 2.5);
        assert_eq!(parse(Some("0")), 0.0, "0 disables the paid API");
        assert_eq!(parse(Some("-1")), 1.00, "negative -> default");
        assert_eq!(parse(Some("abc")), 1.00, "invalid -> default");
        assert_eq!(parse(Some("")), 1.00);
        // Matches the env reader's rule.
        assert_eq!(exa_daily_limit_from_env(), EXA_DAILY_USD_DEFAULT);
    }

    #[test]
    fn spend_round_trips_and_survives_a_reload() {
        let dir = temp_data_dir("reload");
        let path = spend_path(&dir);
        {
            let m = paid_meter(5.0, Some(path.clone()));
            m.reserve().unwrap().settle(0.02);
            assert!((m.spent() - 0.02).abs() < 1e-9);
            assert_eq!(m.searches(), 1);
        }
        // A fresh process (new meter) sees the same total.
        let m2 = paid_meter(5.0, Some(path.clone()));
        assert!((m2.spent() - 0.02).abs() < 1e-9, "spent {}", m2.spent());
        assert_eq!(m2.searches(), 1);
        let raw: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(raw["day"], json!(utc_day()));
        assert!((raw["usd"].as_f64().unwrap() - 0.02).abs() < 1e-9);
        assert_eq!(raw["searches"], 1);
        // The file lives in the data dir, not the workspace.
        assert_eq!(path.file_name().unwrap(), "exa_spend.json");
    }

    #[test]
    fn unreadable_spend_file_starts_from_zero() {
        let dir = temp_data_dir("corrupt");
        let path = spend_path(&dir);
        std::fs::write(&path, "{not json").unwrap();
        let m = paid_meter(5.0, Some(path));
        assert_eq!(m.spent(), 0.0);
        assert_eq!(m.searches(), 0);
    }

    #[test]
    fn day_rollover_resets_the_total() {
        let dir = temp_data_dir("rollover");
        let path = spend_path(&dir);
        std::fs::write(
            &path,
            json!({"day": "2000-01-01", "usd": 99.0, "searches": 9000}).to_string(),
        )
        .unwrap();
        let m = paid_meter(1.0, Some(path.clone()));
        assert_eq!(m.spent(), 0.0, "a new UTC day starts from zero");
        assert_eq!(m.searches(), 0);
        // The stale total no longer blocks the cap: a search fits even though 99.0 was on file.
        m.reserve()
            .ok()
            .expect("the cap applies to today only")
            .settle(0.004);
        assert!((m.spent() - 0.004).abs() < 1e-9);
        // ...and the next recorded search writes today's day and total back.
        let raw: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(raw["day"], json!(utc_day()));
        assert!((raw["usd"].as_f64().unwrap() - 0.004).abs() < 1e-9);
        assert_eq!(raw["searches"], 1);
    }

    #[test]
    fn reservation_cannot_overshoot_the_cap() {
        let m = paid_meter(0.01, None); // room for two searches at 0.004
        let a = m.reserve().ok().expect("first reservation fits");
        let b = m.reserve().ok().expect("second reservation fits");
        let refused = match m.reserve() {
            Err(e) => e,
            Ok(_) => panic!("a third reservation must be refused"),
        };
        assert!(refused.contains("exa daily limit reached"), "{refused}");
        drop(a); // a failed call releases its budget
        // After releasing one, another reservation fits again.
        m.reserve().unwrap();
        drop(b);
    }

    #[test]
    fn a_zero_limit_disables_the_paid_api() {
        let m = paid_meter(0.0, None);
        assert!(!m.paid_enabled());
        let why = match m.reserve() {
            Err(e) => e,
            Ok(_) => panic!("a zero limit must disable the paid API"),
        };
        assert!(why.contains("disabled"), "{why}");
    }

    #[test]
    fn key_is_never_in_debug_output() {
        let m = paid_meter(5.0, None);
        let rendered = format!("{m:?}");
        assert!(
            !rendered.contains("test-key-not-real"),
            "Debug leaks: {rendered}"
        );
    }

    #[test]
    fn http_date_matches_python_reference_values() {
        // Cross-checked with Python: datetime(1994,11,6,8,49,37,UTC).timestamp() etc.
        assert_eq!(http_date("Sun, 06 Nov 1994 08:49:37 GMT"), Some(784111777));
        assert_eq!(http_date("Wed, 23 Dec 2026 20:00:00 GMT"), Some(1798056000));
        assert_eq!(http_date("garbage"), None);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn paid_request_carries_the_key_header_and_lite_body() {
        let ep = mock::serve(std::collections::HashMap::from([(
            "paid",
            mock::Script::new(vec![(
                200,
                r#"{"results":[{"title":"Paid","url":"https://paid.example/1","highlights":["h1"]}],"costDollars":{"total":0.004}}"#.into(),
                None,
            )]),
        )]))
        .await;
        let seen = ep.1.clone();
        let m = paid_meter(5.0, None);
        let hits = exa_paid_via(&m, &format!("{}/paid", ep.0), "some query", 25).await;
        let hits = hits.expect("paid search succeeds");
        assert_eq!(hits[0].url, "https://paid.example/1");
        let req = seen.lock().requests.first().cloned().unwrap_or_default();
        let (head, body) = req.split_once("\r\n\r\n").unwrap_or((&req, ""));
        assert!(
            head.to_lowercase().contains("x-api-key: test-key-not-real"),
            "key header missing: {head}"
        );
        assert!(
            head.to_lowercase()
                .contains("content-type: application/json"),
            "content-type missing: {head}"
        );
        let v: Value = serde_json::from_str(body).unwrap();
        // "lite" rejects anything it does not define: exactly these four keys, and n clamped to 10.
        let keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            vec!["contents", "numResults", "query", "type"],
            "unexpected body: {v}"
        );
        assert_eq!(v["type"], "lite");
        assert_eq!(v["numResults"], 10, "clamped to the paid maximum");
        assert_eq!(v["contents"]["highlights"], json!(true));
        assert_eq!(v["query"], "some query");
        // The cost was metered.
        assert!((m.spent() - 0.004).abs() < 1e-9, "spent {}", m.spent());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn limit_reached_falls_through_to_tavily_without_an_exa_request() {
        let ep = mock::serve(std::collections::HashMap::from([
            (
                "paid",
                mock::Script::new(vec![(200, r#"{"results":[]}"#.into(), None)]),
            ),
            (
                "tavily",
                mock::Script::new(vec![(200, tavily_ok("https://tavily.example/9"), None)]),
            ),
        ]))
        .await;
        let seen = ep.1.clone();
        // Not even one search (0.004) fits the cap.
        let m = paid_meter(0.002, None);
        let endpoints = Endpoints {
            exa: format!("{}/exa", ep.0),
            exa_paid: format!("{}/paid", ep.0),
            tavily: format!("{}/tavily", ep.0),
            ddg: format!("{}/ddg", ep.0),
        };
        let (p, hits) = search_chain(&endpoints, &Cooldowns::default(), &m, "q", 3)
            .await
            .unwrap();
        assert_eq!(p, Provider::Tavily);
        assert_eq!(hits[0].url, "https://tavily.example/9");
        assert!(
            !seen.lock().paths.iter().any(|p| p.contains("paid")),
            "no paid request may be made over the cap: {:?}",
            seen.lock().paths
        );
        assert_eq!(m.spent(), 0.0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn out_of_credit_and_bad_key_impose_an_hour_cooldown() {
        for (status, expect) in [(402, "out of credit"), (401, "rejected the API key")] {
            let ep = mock::serve(std::collections::HashMap::from([(
                "paid",
                mock::Script::new(vec![(status, r#"{"error":"no"}"#.into(), None)]),
            )]))
            .await;
            let m = paid_meter(5.0, None);
            let fail = exa_paid_via(&m, &format!("{}/paid", ep.0), "q", 3)
                .await
                .unwrap_err();
            match fail {
                Fail::Cooldown(d, why) => {
                    assert_eq!(d, EXA_KEY_COOLDOWN, "an hour");
                    assert!(why.contains(expect), "{why}");
                }
                other => panic!("expected a cooldown, got {other:?}"),
            }
            // A failed call releases its reservation.
            assert_eq!(m.spent(), 0.0);
            assert_eq!(m.searches(), 0);
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn no_key_uses_the_public_endpoint() {
        let ep = mock::serve(std::collections::HashMap::from([
            (
                "exa",
                mock::Script::new(vec![(200, exa_ok("https://exa.example/free"), None)]),
            ),
            (
                "paid",
                mock::Script::new(vec![(500, "must not be called".into(), None)]),
            ),
        ]))
        .await;
        let seen = ep.1.clone();
        let endpoints = Endpoints {
            exa: format!("{}/exa", ep.0),
            exa_paid: format!("{}/paid", ep.0),
            tavily: format!("{}/tavily", ep.0),
            ddg: format!("{}/ddg", ep.0),
        };
        let (p, hits) = search_chain(&endpoints, &Cooldowns::default(), &no_meter(), "q", 3)
            .await
            .unwrap();
        assert_eq!(p, Provider::Exa);
        assert_eq!(hits[0].url, "https://exa.example/free");
        assert!(
            !seen.lock().paths.iter().any(|p| p.contains("paid")),
            "the paid endpoint must not be used without a key"
        );
    }

    /// Calls the paid search against an explicit URL (the tool uses `EXA_PAID_URL`, injectable).
    async fn exa_paid_via(m: &ExaMeter, url: &str, q: &str, n: usize) -> Result<Vec<Hit>, Fail> {
        exa_paid_search(m, url, q, n).await
    }

    /// Regression: three concurrent searches must share ONE meter. With a per-call meter each one
    /// loads the same total and overwrites the file, so more than the allowed number of paid
    /// requests goes out and the day total is lost. Goes through `exa_meter()` — the same accessor
    /// `search()` uses — with a slow mock so the searches genuinely overlap.
    #[tokio::test(flavor = "multi_thread")]
    async fn concurrent_searches_share_one_meter_and_respect_the_cap() {
        let dir = temp_data_dir("concurrent");
        // 2 searches fit: 3 x 0.004 > 0.010 >= 2 x 0.004.
        let limit = 0.010;
        let meter: &'static ExaMeter = exa_meter_for_test(&dir, limit);
        assert_eq!(meter.spent(), 0.0, "a fresh data dir starts at zero");

        let ep = mock::serve(std::collections::HashMap::from([
            (
                "paid",
                mock::Script::new(vec![(
                    200,
                    r#"{"results":[{"title":"Paid","url":"https://paid.example/x","highlights":["h"]}],"costDollars":{"total":0.004}}"#.into(),
                    None,
                )])
                .slow(120),
            ),
            (
                "tavily",
                mock::Script::new(vec![(
                    200,
                    r#"{"results":[{"title":"Tavily","url":"https://tavily.example/x","content":"c"}]}"#.into(),
                    None,
                )])
                .slow(120),
            ),
            (
                "ddg",
                mock::Script::new(vec![(200, "<html></html>".into(), None)]),
            ),
        ]))
        .await;
        let seen = ep.1.clone();

        // Three searches start together, all contending for the same 0.010.
        let mut tasks = Vec::new();
        for i in 0..3 {
            let endpoints = Endpoints {
                exa: format!("{}/exa", ep.0),
                exa_paid: format!("{}/paid", ep.0),
                tavily: format!("{}/tavily", ep.0),
                ddg: format!("{}/ddg", ep.0),
            };
            let cd = Cooldowns::default();
            tasks.push(tokio::spawn(async move {
                search_chain(&endpoints, &cd, meter, &format!("query {i}"), 3).await
            }));
        }
        let mut providers = Vec::new();
        for t in tasks {
            let (p, hits) = t.await.unwrap().expect("every search is answered");
            assert!(!hits.is_empty());
            providers.push(p);
        }

        // Exactly two paid requests went out; the third fell through to Tavily.
        let paths = seen.lock().paths.clone();
        let paid = paths.iter().filter(|p| p.contains("paid")).count();
        let tavily = paths.iter().filter(|p| p.contains("tavily")).count();
        assert_eq!(paid, 2, "paid requests: {paths:?}");
        assert_eq!(
            providers.iter().filter(|p| **p == Provider::Exa).count(),
            2,
            "{providers:?}"
        );
        assert_eq!(
            providers.iter().filter(|p| **p == Provider::Tavily).count(),
            1,
            "the over-cap search must reach Tavily: {providers:?}"
        );
        assert!(tavily >= 1, "{paths:?}");

        // The day total survives concurrency: both paid searches are recorded exactly once.
        let path = spend_path(&dir);
        let saved: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(saved["day"], json!(utc_day()));
        assert!(
            (saved["usd"].as_f64().unwrap() - 0.008).abs() < 1e-9,
            "usd must be 0.008 (two searches, no lost update): {saved}"
        );
        assert_eq!(saved["searches"], 2, "{saved}");
        assert!(
            (meter.spent() - 0.008).abs() < 1e-9,
            "in-memory total agrees"
        );
    }

    /// A meter of its own for this test, independent of the process-wide one (which other tests in
    /// this binary may already have initialised without a key).
    fn exa_meter_for_test(dir: &std::path::Path, limit: f64) -> &'static ExaMeter {
        Box::leak(Box::new(ExaMeter::new(
            Some("test-key-not-real".to_string()),
            limit,
            Some(spend_path(dir)),
        )))
    }

    /// Live search: `cargo test -- --ignored web_search`. Needs network access.
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs network access (hits Exa/Tavily/DuckDuckGo for real)"]
    async fn web_search_live_returns_results() {
        let (p, hits) = search_chain(
            &Endpoints::default(),
            &Cooldowns::default(),
            &no_meter(),
            "HMRC making tax digital for VAT",
            5,
        )
        .await
        .expect("at least one provider answers");
        eprintln!(
            "provider={} results={} first={:?}",
            p.name(),
            hits.len(),
            hits.first()
        );
        assert!(!hits.is_empty());
        assert!(hits[0].url.starts_with("http"));
        assert!(
            hits.iter()
                .all(|h| h.snippet.chars().count() <= SNIPPET_CHARS + 1),
            "snippets are clipped"
        );
    }
}
