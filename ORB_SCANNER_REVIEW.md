# ORB pre-market scanner review

Reviewed on this branch (`cursor/orb-gmail-sender-0e49` plus the Gmail login fix). The scanner script and the GitHub Actions workflow were not changed.

**Verdict:** Do not treat these emails as an opening-range-breakout system, and do not size trades off the win rates in the header. The program is a gap screen. It looks for a +3% to +12% move versus yesterday's close, then suggests the nearest call. It never builds an opening range, and the email does not contain an entry price, a stop price, a target, or a number of contracts. The Dec 3 "ARM +5.3%" and "AMD +6.7%" alerts were the prices at 11:20 AM ET, after opening gaps of about +0.7% and +1.6%. Those two names would not have passed a 3% filter at 9:00 AM. The written 70% and 80% win rates come from a different test, with an option model that ignores theta and implied volatility. On a roughly $15k account with $1–2k of free cash, one at-the-money call on AMD can use most of that cash and, if it expires in the money, exercise into about $47k of stock.

## What it actually does

`orb_scanner.py` runs from `.github/workflows/orb_scanner.yml`. The workflow checks out the repo, installs `yfinance`, `pandas`, and `numpy`, and runs `python3 orb_scanner.py --email`. The only secret it uses is `GMAIL_APP_PASSWORD`. It does not call Alpaca or Fidelity.

### 1. When it is supposed to run, and when it has been running

The cron is `0 14 * * 1-5`. GitHub schedules that in UTC, seven days a week in the expression's Monday–Friday, with no New York holiday calendar.

14:00 UTC is 30 minutes before the 9:30 AM ET open only while the U.S. is on standard time:

| Clock | 14:00 UTC in Central | 14:00 UTC in New York | Versus the 9:30 ET open |
| --- | --- | --- | --- |
| Standard time (through Mar 7, 2026, and from Nov 2, 2026) | 8:00 AM CST | 9:00 AM EST | 30 minutes before |
| Daylight time (Mar 8 through Nov 1, 2026) | 9:00 AM CDT | 10:00 AM EDT | 30 minutes after |

The workflow comment says "8:00 AM CST." That label is right in winter and wrong from March through October, when the same UTC minute is 10:00 AM ET. GitHub has no timezone field on `cron`, so one fixed UTC minute cannot mean 9:00 AM ET all year.

Scheduled runs also start late. GitHub's scheduler is best-effort, and this workflow has no guard that exits once the open has passed. Recent scheduled runs on `main`:

| Session | Runner start (UTC) | New York time | Delay vs 14:00 UTC | What the log shows |
| --- | --- | --- | --- | --- |
| Wed Dec 3 | 16:20 | 11:20 AM ET | 2 hr 20 min | VIX 18.7, ARM and AMD flagged, then Gmail login failed |
| Tue Dec 2 | 16:06 | 11:06 AM ET | 2 hr 6 min | VIX 19.1, 0 setups, then Gmail login failed |
| Mon Nov 30 | 14:55 | 9:55 AM ET | 55 min | Monday skip |
| Fri Nov 27 (early close) | 14:44 | 9:44 AM ET | 44 min | VIX 26.0, skip |
| Thu Nov 26 (Thanksgiving, market closed) | 14:50 | 9:50 AM ET | 50 min | VIX 26.9, skip |
| Wed Nov 25 | 14:54 | 9:54 AM ET | 54 min | VIX 33.4, skip |
| Tue Nov 24 | 14:50 | 9:50 AM ET | 50 min | VIX 29.2, skip, then Gmail login failed |
| Mon Nov 23 | 14:52 | 9:52 AM ET | 52 min | Monday skip |

None of those runs started at 9:00 AM ET. The earliest started 14 minutes after the open. Dec 2 and Dec 3 started after the 11:00 AM ET exit the email tells you to use. Logs: [Dec 3](https://github.com/colewthompson01-cmd/trading-automation/actions/runs/47149341335), [Dec 2](https://github.com/colewthompson01-cmd/trading-automation/actions/runs/46922318577).

The console clock and the email clock are `datetime.now()` on the runner. GitHub-hosted runners are UTC. The email then labels that UTC time as "CT," so a 16:20 UTC run would display as 4:20 PM CT.

### 2. Gates, in order

1. **Monday.** If the runner's weekday is Monday, the script prints a skip and returns. On the current branch that return happens before any email. At 14:00–16:00 UTC, Monday UTC is still Monday in New York, so the scheduled window itself is fine. A manual Sunday-evening run in the U.S. is already Monday in UTC and would skip the wrong session.
2. **VIX.** `get_vix_regime()` loads five days of daily `^VIX` bars from Yahoo and uses the last close. Below 15 it skips ("calm"). From 15 through 25 it scans. Above 25 it skips. If Yahoo returns nothing or throws, the scan continues. The comment calls this the prior day's close. The code takes the last bar, which during the session can be today's partial bar. A VIX skip also returns before any email, so the Actions job is green and the inbox is empty.
3. **Each ticker.** The watchlist is fixed: ARM, COIN, AMD, MSTR, HOOD. The comment says those five were kept because a two-year test had high win rates, and that NVDA, TSLA, AAPL, AMZN, MSFT, META, GOOGL, NFLX, PLTR, and CRWD were dropped for win rates under 50%. That is the watchlist being chosen from the same sample used to advertise the edge.

### 3. The gap

`get_premarket_gap()` does:

`gap = (price - previous close) / previous close`

- Price is Yahoo's `preMarketPrice` when that field is present and non-zero. Otherwise it is `currentPrice`.
- Previous close is `regularMarketPreviousClose`, then `previousClose`.
- There is no read of `preMarketTime`, no check that the price is from today, and no check that the cash session is still closed.
- Premarket volume divided by `averageVolume` (a full-day average) is stored and printed. Nothing rejects a name for low volume. The email turns the ratio green at 0.30x of a full day's volume, which is a huge premarket print, and the scanner still passes 0.00x.
- Absolute gap must be at least 3% and at most 12%.
- After that, a down gap is dropped. The log line cites "44% win vs 70% UP" from the backtest. The put branch in the option code and in the email never runs on a normal scan.

Yahoo's `.info` quote is an unofficial scrape, not a Fidelity or SIP quote. It is often fresh, and it is often the regular-session price once `preMarketPrice` has cleared. The Dec 3 reconstruction below is that second case.

On the morning of Dec 4, about 7:57 AM ET, Yahoo still had a fresh `preMarketPrice` for all five names and `preMarketVolume` was empty on all five. An on-time run would have printed `0.00x` volume and would still have been allowed to pass that field. The gaps at that moment were ARM about −5.3%, AMD about +2.2%, COIN about −10.3%, MSTR about −16.0%, and HOOD about −4.4%. Under the written rules that is zero call setups. The Friday expiration bug below would have blocked a call even if one of them had been up 3%.

### 4. Earnings, then the call

`earnings_clear()` looks at `earningsTimestampStart` and `earningsTimestamp` on the Yahoo info dict. It drops the name when that timestamp falls from yesterday through five calendar days ahead. Missing timestamps count as clear. There is no trading-day count and no backup calendar. Around Dec 2–3 none of the five names were inside that window, so the filter did not change those runs. The fail-open path is the one that matters on a day the field is blank.

`check_0dte_liquidity()` then picks an expiration and the strike closest to the price. Direction up uses calls. It keeps the contract when open interest is at least 100. If bid and ask are both positive and the spread is wider than 25% of the midpoint, it rejects. If the bid is zero, the spread test is skipped and the premium shown in the email is the last sale. Yahoo open interest is the prior figure, not a live size. There is no option-volume test, no quote-age test, and no IV test.

The expiration math is wrong after midnight. It compares each expiration date at midnight to `datetime.now()`, then keeps the first one whose `.days` is 0, or else the first whose `.days` is 0 or 1. After midnight, today's date is already in the past, so `.days` is −1. The contract that expires today is skipped. The next calendar day has `.days == 0` and is selected, and the email header still says "0DTE Option."

Checked against Yahoo's chain on Friday Dec 4, about 7:55 AM ET:

- ARM, COIN, MSTR, and HOOD listed `2026-12-04` and then `2026-12-11`. These are Friday weeklies, not an every-day 0DTE chain.
- AMD listed `2026-12-04`, `2026-12-07`, `2026-12-09`, and `2026-12-11` (Friday, Monday, Wednesday).
- For every name, the selector returned no expiration. Friday's contracts were listed. `.days` on `2026-12-04` was −1, and the next date was at least 2. A Friday run reports the chain as illiquid.

On Thursday Dec 3 the same rule selects Friday's expiration (`.days == 0` from Thursday afternoon) and calls it 0DTE. That contract is the next session, not the same day. Moving the runner to Central time would not fix this. The bug is the midnight comparison, and it is already true at 8:00 AM CT.

### 5. What the email contains

For each passing name, sorted by absolute gap: ticker and company, gap percent, previous close and the price used, volume ratio versus average daily volume, call or put and the strike, estimated premium, open interest, spread (or the word "pre-mkt"), the earnings note, and the expiration date.

The rule text in the same message says three different things:

- Header: enter on a breakout of the opening range. Watch the first 5-minute candle at 9:30 ET.
- Row: break above the pre-market high, then buy the call. The pre-market high is not a number in the email, and the code never computes it.
- Footer: enter only on a clean up 5-minute candle at 9:35 ET. Exit at 11:00 AM ET. Stop at 50% of the premium. No averaging. No Mondays. Do not chase a gap already through 10%, which overlaps the 12% hard skip.

The header also states a two-year backtest of a 70% win rate and +29% average option return at an 11:00 ET exit, and the source comment states an 80% win rate when VIX is 15–25. Those sentences are hardcoded. Nothing in this repo regenerates them. `backtest_orb_results.csv` is not checked in.

The Dec 2 and Dec 3 emails did not arrive. The scan finished, then `smtplib` died on login. Those runs on `main` authenticated as `cwthompsonusa@gmail.com` while the app password belongs to the other Gmail account. This branch sends from and to the account that owns the password, and it logs which SMTP step failed. That is a delivery fix. It does not change which names qualify. Once it is on `main`, a repeat of the Dec 3 run would deliver the bad ARM and AMD calls.

## What Dec 2 and Dec 3 actually measured

The logged percents match Yahoo's regular-session price at the time the job ran, divided by the prior regular close. They do not match the opening gap. Source for the bars below: Yahoo 1-minute data through `yfinance`, the same vendor the scanner uses, not the consolidated tape. The scanner's own log lines are the Actions output.

### Wednesday Dec 3, job at 11:20 AM ET

VIX in the log: 18.7, inside 15–25. Yahoo's official daily closes were 18.38 on Dec 2 and 18.46 on Dec 3, so 18.7 was a live or partial reading, not a confirmed prior close.

| Name | Log | Price the log matches | Open vs prior close | 9:00 AM ET premarket vs prior close | Result under a real 9:00 AM gap test |
| --- | --- | --- | --- | --- | --- |
| ARM | +5.3%, call $182.5, OI 274, vol 0.00x | 11:20 print $183.12 vs $173.82 = +5.35% | $174.96, about +0.7% | $173.54, about −0.2% | Below 3%. No call. |
| AMD | +6.7%, call $487.5, OI 242, vol 0.00x | A print near $488.5. The 11:20 bar went $488.00 to $489.67 (+6.6% to +7.0% vs $457.84) | $465.12, about +1.6% | $460.98, about +0.7% | Below 3%. No call. |
| COIN | Down gap, skipped | 11:20 was about −7.6% vs $108.04 | About −9.3% | About −10.8% | Down gap either way. Skipped. |
| MSTR | −12.7%, skipped as too extended | 11:20 $73.29 vs $83.96 = −12.7%, same as the 9:29 premarket print | About −12.9% | About −15.8% | Too extended either way. |
| HOOD | −2.7%, skipped as below 3% | 11:20 $73.39 vs $75.43 = −2.7% | $70.42, about −6.6% | $69.99, about −7.2% | Would have been a down-gap skip, not a "too small" skip. |

ARM's first five minutes (9:30–9:35 ET) traded $174.11–$179.50. By 11:00, the time the email says to be out, ARM was about $182.56. The alert was built at 11:20, with a $182.5 call, after that exit. AMD's first five minutes were about $465–$473, and by 11:20 AMD was about $490. Both "setups" were the morning rally, measured from yesterday's close and labeled as a pre-market gap. Volume printed `0.00x` because `preMarketVolume` was empty, and both names still passed.

### Tuesday Dec 2, job at 11:06 AM ET

VIX in the log: 19.1. Zero names passed. The logged gaps still match the 11:05 ET price, not the open:

- ARM logged −2.5%. The 11:05 print was about −2.4% versus Monday's close. The 9:30 open was about −3.5%, which would have been a down-gap skip rather than a "below 3%" skip.
- HOOD logged +1.9%. The 11:05 print was about +1.9%. The 9:00 AM premarket print was about −1% versus Monday's close. The sign flipped after the open, and the scanner called the later price a gap.

A zero-setup morning can be the right outcome and still be the wrong measurement. Dec 2 is that case.

## Is this an opening-range breakout?

A tradeable opening-range rule specifies the window (the first 5, 15, or 30 minutes), the break level, the stop, the target or the time stop, and the size. This scanner does the first step of a different idea: it screens a gap, then stops.

| Piece | In this scanner |
| --- | --- |
| Opening range | Not computed. The job is designed to finish before 9:30, so the first 5 minutes do not exist yet. A late run could see them, and the code still does not read intraday bars. |
| Entry | Three prose versions, and no price. The backtest uses a fourth: it enters at the open of the second 5-minute bar when that open is at or above 99.8% of the first bar's high. That keeps strong first candles. It does not wait for a later bar to trade through the range. |
| Stop | "50% of premium" in the email. No underlying price, no order, no check that a path through the stop happened before the 11:00 mark. |
| Target | No price target. The time stop is the sentence "exit at 11:00 AM ET." |
| Size | No contracts, no debit, no max loss in dollars. |
| Direction | Long calls only. Puts are implemented and then removed by the up-gap filter. |

So the product is a gap screen that suggests a call, with opening-range instructions pasted into the email.

`backtest_orb.py` is closer to an ORB than the live script is, and it still is not the live script. It gaps off the regular open, not the premarket price. It does not place the Monday skip, the earnings skip, or a VIX ceiling of 25 into the headline win rate. Its `vix_ok` flag treats VIX above 25 as acceptable. The live scanner rejects that band. The multi-year data path is Polygon (`fetch_via_polygon`), while the `--years` help text says Alpaca. The default path is 60 days of Yahoo 5-minute bars with premarket turned off.

The option profit in that file is `stock move × 0.50 / 0.015`, capped at +100% and −50%. A flat stock is a 0% option result in the model. A short-dated at-the-money call that goes nowhere loses money to theta, to the spread, and often to IV coming in after the gap. A win is any stock move in the right direction, including a few cents. The exit time labeled best is chosen after seeing the five exit columns. The watchlist was then reduced to the tickers that won in that sample. The source comment's "ARM 87.5%" does not come with a trade count. 87.5% is what 7 wins out of 8 looks like, and it is also what 14 out of 16 looks like. The email does not say which.

That is why the 70%, +29%, and 80% lines are not evidence you can bet a cash sleeve on.

## Bugs and edge cases

**Late run replaces the gap with the live price.** This is the failure that produced the Dec 3 calls. `preMarketPrice or currentPrice` silently changes meaning after Yahoo clears the premarket field. Combined with a cron that has been 44–140 minutes late, the screen measures "how far has it moved since yesterday" in the middle of the session.

**Daylight time puts 14:00 UTC after the open** even when GitHub is on time. From March 8 through November 1 that is 10:00 AM ET, which is already 30 minutes into the session the email says to enter at 9:35 and 60 minutes before the 11:00 exit.

**Friday expiration is invisible, and other days are labeled 0DTE.** Shown live on Dec 4: today's contracts were listed for all five symbols and the selector returned none. Thursday selects Friday and the header says 0DTE. ARM, COIN, MSTR, and HOOD do not have a daily expiration chain. AMD adds Monday and Wednesday. The module comment ("daily or frequent 0DTE") overstates the chain.

**A zero bid skips the only quote-quality check.** The 25% spread cap runs only when bid and ask are both positive. Premarket is exactly when those are often zero. The contract then passes on open interest and a last sale. On Dec 4 at about 7:57 AM ET, the ARM Friday $165 call was $0.00 by $0.00, last $14.40, open interest 684. The current rule would accept that as an estimated $1,440 contract. The AMD Friday $467.5 call did have a market, $6.60 by $10.65 (about 47% of the mid), so the spread cap would have rejected AMD. The safer quote gets rejected and the blank quote gets through.

**Volume confirmation is a label.** Dec 3's two passes were `0.00x`. The same field was empty on all five names at 7:57 AM ET on Dec 4, during real premarket. Dividing a partial premarket print by full-day average volume also makes the green 0.30x threshold a poor scale for 9:00 AM.

**Holidays and half-days.** The cron fires Monday–Friday of the civil calendar. Thanksgiving 2026 (Nov 26) ran at 9:50 AM ET. VIX printed 26.9 and the ticker loop never started. Yahoo's official close that day was 26.80. If the last bar had been 20, the script would have scanned a closed market with leftover quotes. Black Friday (Nov 27) is a 1:00 PM ET close. The log skipped it because VIX printed 26.0. The prior session's official close was 26.80, which is also above 25, so the skip agrees with a prior-close rule even though 26.0 is not that official print. Yahoo's Nov 27 close later settled at 23.81, inside the 15–25 band, and that close did not exist yet at 9:44 AM. There is no half-day path. The 11:00 ET exit would have fallen inside the short session. The script never says the session ends at 1:00 PM.

**VIX fails open, earnings fail open, data failures look like a quiet day.** An exception or an empty VIX frame scans anyway. An empty earnings field is "clear." If every ticker throws, the email is "No ORB setups today," the same message as a real quiet morning. Monday and out-of-band VIX produce no email at all on this branch. Older code (Nov 23 and Nov 24) did try to email those skips, which is how the Gmail login failure showed up on a day with nothing to trade.

**Down gaps are measured and thrown away.** COIN, MSTR, and HOOD were the real premarket moves on Dec 3. Tier 2 approval includes long puts. The scanner will not suggest one. That can be a deliberate book rule. It should be one sentence, not a second unused code path with its own entry text.

**Hardcoded claims and thresholds.** Gap 3% and 12%, VIX 15 and 25, open interest 100, spread 25%, earnings window of 5 calendar days, the five tickers, the 50% stop, the 11:00 exit, and the win-rate sentences all live in the source. The email will keep saying 70% and +29% after the rules change, because those sentences are not computed.

**Runner timezone shows up in three places.** The cron minute, the "CT" label on a UTC clock, and Monday via `weekday()`. The expiration bug is independent of timezone.

## Risk on about $15k, with $1–2k free to trade

The account is about $14–15k. The cash that can actually pay for an option is usually $1–2k. Those are different limits.

- The cash limit is whether the debit fits in the $1–2k. If it fits, the order can go through.
- The risk limit is the debit as a percent of the whole $15k, because a long option can go to zero. The email's 50% stop is a sentence. Nothing in the scanner, and nothing at Fidelity, will sell the call for you at 11:00 or at half the premium.
- One percent of $15k is $150. Two percent is $300. A 50% stop only lands near 1% of the account if the debit itself is about $300. If the stop is missed, the debit has to be the number you were willing to lose.

What one contract costs on this watchlist, from Yahoo at about 7:57 AM ET on Dec 4 (premarket quotes, not a Dec 3 fill, and not a price Fidelity would guarantee):

| Contract | Yahoo quote | One contract | Versus $15k if it expires worthless | Versus $1–2k cash |
| --- | --- | --- | --- | --- |
| AMD Fri $467.5 call | $6.60 bid / $10.65 ask | $660 to $1,065 | About 4% to 7% | Half of $2k, or more than $1k |
| ARM Fri $165 call | No bid or ask, last $14.40 | $1,440 on that last sale | About 10% | Most of a $2k balance |
| HOOD Fri $72 call | $0.50 bid / $3.65 ask | $50 to $365 | The ask is about 2.4% | Fits in the cash |
| COIN Fri $97 call | No bid or ask, last $2.55 | $255 on that last sale | About 1.7% | Fits in the cash |
| MSTR Fri $71 call | No bid or ask, last $2.50 | $250 on that last sale | About 1.7% | Fits in the cash |

AMD's spread that morning was about $4.05 a share, $405 a contract, before the stock moved. That is already more than 2% of a $15k account, and it is wider than the scanner's 25% cap, so this particular AMD quote would have been rejected. The point of the row is the contract size. A name the filter accepts on a tighter morning is still one contract, and one AMD contract is a large fraction of the cash sleeve. Two Dec-3-style signals in one email (ARM and AMD together) do not fit in $1–2k if each call is several hundred dollars. The email sorts by gap and does not say "pick one."

The strike choice makes the debit larger, not smaller. The code buys the strike closest to the price it just observed. That is about a 0.50-delta at-the-money call: the most expensive strike in the chain per unit of "being right," and the one with the most theta per hour. On a 0DTE or next-day call, after the stock has already gapped or already rallied, the premium includes the elevated IV. If the stock then sits still, the call loses money. The backtest's +29% figure is a stock-move formula with a made-up 1.5% premium. It does not include that decay, the spread, or IV falling once the open is done.

The $1–2k cash cap does not make an AMD call a small trade. A $1,065 ask fits in $2k of cash and is about 7% of the account if the call expires worthless. A 50% stop, if it filled at the model price, would still be about $530, roughly 3.5% of the account and a quarter to a half of the cash. Wide markets fill worse than the model. HOOD's $0.50 by $3.65 market can show a large loss on the quote alone.

Exercise is the part the cash sleeve does not cover. A long call that finishes in the money is commonly auto-exercised into 100 shares.

- AMD around $470 is about $47,000 of stock. Around the Dec 3 price of $488 it is about $49,000. Either number is larger than the $15k account.
- ARM around $165–$183 is about $16,500–$18,300, also about the whole account or more.
- COIN, MSTR, and HOOD in the $70–$100 area are about $7,000–$10,000 of stock. That can fit inside $15k of equity only by turning most of the account into one stock, and it cannot be paid for out of $1–2k of cash.

The 11:00 AM ET exit is what keeps that from happening. It has to be done by hand, including on a day the email arrives at 11:20. A Friday weekly that is still open into the close is the contract these chains actually list.

Two account rules sit under the strategy as written, both because the plan is a same-day round trip and the equity is under $25k:

- In a margin account, round trips count toward pattern-day-trader limits (three day trades in five business days under $25k). A fourth flag restricts day trading. Entering at 9:35 and selling at 11:00 is a day trade every time the rules are followed.
- In a cash account, options settle the next business day. Spending the $1–2k and selling the call the same morning does not free that cash for a second name, or for the next morning's email, until settlement. Reusing unsettled proceeds is a good-faith violation.

Tier 2 is what actually fits these dollar amounts. You can buy calls and puts, and you can buy spreads. A debit call spread has a max loss equal to the debit. A debit of $150–$300 is 1–2% of a $15k account and leaves most of the $1–2k cash unused. A single at-the-money AMD call cannot be sized to $150, because the minimum size is one contract and the contract costs several times that. The scanner never suggests a spread. It suggests the long call only.

MSTR and COIN add a separate IV problem even when the dollar premium looks small. They are high-IV, crypto-linked names. A $250 contract that expires worthless is only about 1.7% of the account, and it is still a short-dated option bought after a large gap, which is when the implied move is already the most expensive. The earnings window is the only IV control, and it fails open.

## Is there an edge, and can Alpaca answer that cheaply?

There is no evidence in this repo that the live scanner has an edge. The percents in the email describe a backtest that does not implement the live rules, scores wins on the stock, and invents the option return. The only live samples we can see are the recent Actions runs. On the one morning that produced calls, the calls were a late reading of a rally whose opening gaps were under 2%.

A shares-only Alpaca test is feasible and cheap, and it was not run. `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` are not set in this environment. They are used by the 0DTE workflow, not by the ORB workflow. GitHub secrets were not pulled down for this review.

What the test would cost and cover:

- Symbols: ARM, COIN, AMD, MSTR, HOOD. ARM's listing is September 2023, so a 2024–2026 window has all five.
- Bars: 1-minute, IEX feed, roughly January 2024 through December 2026. About 740 sessions × 390 minutes × 5 symbols is on the order of 1.4 million bars. Alpaca pages 10,000 bars, so this is on the order of 150 requests. On the free IEX feed that is a few minutes and no market-data subscription.
- IEX is one exchange and a small share of volume. Opens and breakout prints will differ from the Nasdaq or NYSE print Fidelity shows. That is acceptable for a rough stock test and useless for option fills.
- Two stock books, no option pricing. First: buy at 9:30 only when the open gap is +3% to +12%, sell at 11:00 ET, against buy-and-hold of the same five names. Second: a real 5-minute opening range on those gap days, enter only on a later trade through the high, stop at the 5-minute low, time stop 11:00, and count a stop hit on the path instead of marking the 11:00 price only. Report trade count, average result, and the worst losing streak with Mondays removed and with prior-day VIX between 15 and 25.
- Yahoo cannot substitute for this. One-minute history there is about seven days, and five-minute history is about sixty.

A good result on that test would be evidence about a stock ORB. It would not rescue the live email. The live email does not trade that rule, and a long call's result will be worse than the stock's result whenever the stock move is smaller than the premium you paid, which is the usual case after a gap. A bad result would be enough to retire the 70% line.

## What to change, in order

Nothing below was applied. The live script and the workflow are as they were.

### Must-fix

1. **Stop the scan once it is 9:25 AM ET or later.** Print the reason and do not email a setup. Dec 3 at 11:20 AM ET turned a +0.7% and a +1.6% open into a +5.3% ARM call and a +6.7% AMD call, both after the 11:00 exit in the footer. The Gmail fix will start delivering that kind of run.
2. **Use a premarket price only.** Require `preMarketPrice` and a `preMarketTime` from this morning, before the open. If either is missing, skip the ticker. Do not substitute `currentPrice`.
3. **Pick the expiration by date.** Compare `YYYY-MM-DD` strings, or dates, to today's date in New York. On Dec 4 the Friday contracts were listed and the selector returned nothing. On Thursday it selects Friday and the header still says 0DTE. These five names are Friday weeklies (AMD also has Monday and Wednesday), so the email should show the real date and stop calling the product 0DTE unless that date is today.
4. **Take the 70%, +29%, and VIX-80% sentences out of the email** until a test that matches the live rules produces them. Leave the sample size next to any rate you put back.
5. **Put a size in the alert, tied to the $15k and the $1–2k.** One name. Debit no larger than a stated percent of the $15k account (1% is $150, 2% is $300), and the debit has to fit in that day's cash. Count the whole premium as the loss if the 11:00 exit is missed. State that an in-the-money expiration buys 100 shares, and that AMD-sized exercise (about $47k) is larger than the account.
6. **Reject a contract with a zero bid.** Open interest of 100 plus a stale last sale is how a blank premarket quote becomes a $1,440 ARM call. Keep a spread cap, and set it tighter than 25% of the mid if the cash sleeve is $1–2k. The AMD market this morning was $6.60 by $10.65.

### Should-fix

1. **Move the cron earlier so daylight time is still before the open.** 13:00 UTC is 8:00 AM ET on standard time and 9:00 AM ET on daylight time. Keep the 9:25 abort anyway. Every recent scheduled run was late by 44 minutes or more, which a better UTC minute does not solve. GitHub will not hold a slot at 9:00 ET sharp.
2. **Skip full holidays, and say so on early-close days.** Thanksgiving ran. The VIX number happened to block it. A half-day (Black Friday, the day before July 4, Christmas Eve) should at least be named in the email, because the session ends at 1:00 PM ET.
3. **Make the VIX gate the prior session's close, and fail closed.** If Yahoo has no bar, skip the day. Email one line on a VIX skip and on Monday so a green Actions run is visible. The backtest's "high VIX is allowed" flag and the scanner's "VIX above 25 is blocked" rule should be the same rule, or the email should stop citing that backtest.
4. **Earnings from a calendar, in trading days, with a missing date treated as unknown.** The info-dict timestamps fail open, and "clear" then reads as a check that passed.
5. **One entry rule, with the prices filled in.** Either "the premarket high is $X, the stop is $Y" or "wait for the 9:30–9:35 high and low, which this email does not know yet." The current text mixes an opening-range break, a premarket-high break, and a 9:35 candle.
6. **Volume: enforce a minimum or drop it from the "filters passed" line.** Empty `preMarketVolume` is currently a pass at `0.00x`. If you keep a ratio, compare premarket volume with a typical premarket volume, not with the full-day average. The 0.30x green mark is the wrong scale at 9:00 AM.
7. **Say that down gaps are out of the book,** or actually suggest the put. The account can buy puts. The code builds that path and then drops every down gap. Dec 3's real gaps were COIN, MSTR, and HOOD to the downside.
8. **Label the email clock in New York time** from a timezone-aware timestamp. The runner's naive clock labeled "CT" was six hours off on Dec 3.
9. **If every ticker errors, send a data-failure note,** not "No ORB setups today."

### Nice-to-have

1. **A second note after 9:35 ET** with the actual 5-minute high and low, a stop, and the 11:00 time stop, on the names that were still valid at 9:00. That is the point at which this becomes an opening-range trade. The premarket email cannot be that trade.
2. **Suggest a debit spread instead of the naked call** when the at-the-money call costs more than the risk budget. Tier 2 allows it. A $150–$300 debit is 1–2% of the $15k account. One AMD call is not.
3. **Run the Alpaca IEX stock test** described above before any win rate goes back into the header. Keep it shares-only. Publish the trade count.
4. **Stop selecting the watchlist by the same backtest that is quoted as the edge.** Five survivors of an in-sample cut will look good in the comment and ordinary out of sample.

## Short version

The scanner emails a nearest call when Yahoo's price is 3% to 12% above yesterday's close, VIX's last bar is 15 to 25, it is not Monday, and a near-dated call has some open interest. It does not trade an opening range. On Dec 3 it would have told you to buy ARM and AMD calls at 11:20 AM ET for a move that had already happened, and the email failed to send only because Gmail rejected the login. Fix the late-run guard, the premarket price, the expiration date, and the position size before using the next email. Until there is a share-level test with a real trade count, the 70% line is a claim in the template, not a result.
