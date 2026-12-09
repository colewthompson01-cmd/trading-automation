# Swing, ORB, and 0DTE audit

The short version: the published swing screen does not have a demonstrated edge, and the 0DTE / opening-range emails were never an options backtest. After realistic fills, costs, and a split that was not used to pick the rules, the swing book compounded at a few percent a year. SPY buy-and-hold over the same windows compounded at about 9% a year and then about 19% a year. That comparison is biased in the stock screen's favor, because the universe is today's S&P 500 and Nasdaq-100, not the membership as it stood at the time. It still lost.

Nothing in the improvement tests cleared a bar that was written down before the run and also beat both SPY and a plain 6-month relative-strength sort. The one change the bar did accept was dropping the +40% 6-month relative-strength floor. That version is better than the old floor and still loses to SPY. The Sunday email still runs. It is labeled as a research log, not a trade.

The Polygon API key is not in the repo. It was exposed in a chat. Rotate it in the Polygon dashboard and in the GitHub secret. This change set does not read or rewrite secrets.

## What is actually in the repo

The notes described `research_breakouts.py`, a 964-event study, and a 7-year walk-forward of 183 trades at +6.46% expectancy and +55% at one year. None of that code or data is in the repository. There is no walk-forward procedure to inspect. The swing scanner's own header, before this change, cited both "1,586 trades" and, in the commit that installed the profile, "183 trades" and "+55% EV at 1yr." Those cannot all be the same test. The last commit said removing a +150% relative-strength ceiling kept the same 183 trades and lifted expectancy from +6.46% to +6.68%. A ceiling that binds cannot leave the trade list identical and the win rate changed. The ceiling constant was deleted and the check that used it was not, so the Sunday job raises `NameError` as soon as a name reaches the selector.

What is scheduled:

| Job | When | What it does |
| --- | --- | --- |
| `swing_scanner.py` | Sunday 6:00 p.m. CT (`0 0 * * 1` UTC) | Scores the hardcoded S&P 500 list and emails one name |
| `orb_scanner.py` | Weekdays 8:00 a.m. CT | Five-name pre-market gap list for 0DTE calls |
| `0dte_scanner.py` | Weekdays 8:45 and 9:30 a.m. CT | Multi-ticker 0DTE score, writes `latest_scan.json` |
| `morning_briefing.py` | Weekdays 7:00 a.m. CT, and 3:15 p.m. CT with `--post` | Market brief |

`backtest_orb.py` and `backtest_0dte.py` exist. Neither prices an option. `backtest_results.csv`, the file the weight optimizer reads, is gitignored and not in the tree.

## Bugs and bias in the swing screen

**The claimed test cannot be rerun.** There is no script, no trade list, and no universe file behind +6.46% or +55%.

**The Sunday job crashes.** `select_top_n` still compared against `MAX_RS6M` after that name was removed. Fixed by deleting the check. The ceiling almost never changed the top name anyway (231 trades versus 232 in 2018–2022, and the same 197 trades after 2022).

**Entry was the same close that built the signal.** The email said "entry at current price." On Sunday that price is Friday's close, which you cannot buy. The rebuilt test buys the next session's open. Doing it the old way, with no costs, did not produce the claimed edge either: out-of-sample expectancy was +1.90% per trade at the Friday close versus +2.05% at the next open with no costs, and +1.95% at the next open with 5 bps of slippage each side. Fill timing is not where +6.46% came from.

**Stops were checked on the latest close.** A gap through the stop was recorded at the close, if it was recorded at all. In the rebuilt test, 54 of 429 exits (about 13%) gapped through the 10% stop and filled at the open. Those lost 11.8% on average. A stop that held the level lost 10.1% after costs. Same-bar stop and target is counted as a stop.

**No costs in the old claim.** Fidelity stock commissions are $0. Slippage of 5 bps a side, and a check at 10 bps, moves out-of-sample expectancy from +2.05% (no cost) to +1.95% and +1.85%. Costs are not the reason the book loses to SPY.

**The universe is a survivor list, and it includes names that became famous later.** The live list is a current S&P 500 snapshot pasted into the file (GOOG and GOOGL both, plus acquired tickers that no longer trade). The rebuilt universe is the current S&P 500 plus the current Nasdaq-100: 503 S&P names and 15 Nasdaq-100 names that are not in the S&P 500, 514 of them with enough history. A current S&P name cannot be bought before its Wikipedia "date added" (SMCI is eligible only from 18 March 2024; it produced one trade, a stop). Nasdaq-100-only names have no free point-in-time membership, so MSTR and ARM are eligible for their whole history. Companies that left either index are missing. That bias inflates results.

The whole positive sum of trade returns is five names: GE, NUE, META, VLO, and NVDA. Their returns sum to more than the book's entire sum. Every other ticker together sums to about -1.88 (simple sum of per-trade returns, not compounded). MSTR, a name the old notes treated as the kind of winner the universe was built to catch, was picked 20 times and summed to about -7.5%.

**Weights and thresholds were fit on the same stories they were judged by.** The header called the weights "data-driven" from the missing study. Equal weights were worse in 2018–2022 and about the same after. That is not evidence the 25/20/20/15/10/10 split was discovered rather than chosen. The +40% relative-strength floor, the +150% ceiling, score >= 60, RSI < 68, and the 4-week return cap are the same kind of choice. Only the floor was tested as a hard on/off switch here, because that was the rule the live code claimed was optimal.

**The quietness bonus does nothing.** Any 4-week return at or below +2% already scores 100, so the later "+15 if it pulled back 3–10%" never changes a score.

**The time-stop text did not match the code.** The email said 30 trading days. `TIME_STOP_DAYS` was 252 and was not used. The date written on the pick was `today + 365` calendar days. The email now says about one year, and the date uses 252 trading days scaled to calendar days.

**Picks were never recorded.** The exit checker only looks at `swing_positions.json`. Nothing in the scanner writes a new position, so the exit section could not fire on the names the email had just recommended. That is unchanged on purpose: this screen should not open a tracked position you did not take.

**The score gate ran on the wrong list.** Relative strength and the score were known for every name, but the live code threw away everything outside the top 25 before applying the gates. The score gate now runs on the full list. Sector is still only known for the 25 names that get a fundamentals call, which is enough for a one-name pick.

**"Walk-forward" was not one.** A walk-forward refits on a window and tests the next window, repeatedly. There is no such loop in the repo. This study freezes the published rules, uses 2018–2022 as the first sample and 2023 through the latest download (late 2026) as the holdout, and does not retune after seeing the holdout. The adoption rule was written in `backtest_swing.py` before the run: a variant had to beat the published rules by at least one percentage point of expectancy, with a higher profit factor, at least 25 trades, and a drawdown not more than 5 points worse, in both periods. Beating SPY's CAGR and beating a plain 6-month relative-strength sort were required before calling anything an edge. One variant passed the first bar. None passed the second.

## How the rebuilt test works

`backtest_swing.py` downloads split- and dividend-adjusted daily bars from the start of 2015, builds the indicators the scanner uses (including the simple 14-day RSI, not Wilder's), and scores the last session of each week. The trade starts at the next session's open. A 10% stop or 30% target that gaps through fills at the open. If the same bar trades both, the stop fills. Slippage is 5 bps a side. The account path starts at $14,000, risks 1% of marked equity, allows fractional shares, and holds at most six names. Signals the cash or the slot count cannot take are skipped. Each test window liquidates leftovers at its own end so the two windows do not share P&L.

The per-trade statistics count every signal, including ones a $14,000 account cannot hold at the same time. The CAGR is the account path. Both are reported because the old claim was a per-trade expectancy, and the account is what you would have lived through.

A hand check of the first trade (ALGN, signal 5 Jan 2018, buy the 8 Jan open at 242, 30% target at 314.60) matches the log: the high first traded through 314.60 on 24 May 2018, and the recorded return is +29.87% after costs. The fill self-tests cover a gap through the stop, a bar that hits both stop and target, and a trailing stop that is not allowed to use today's high against today's low.

## Swing results

Published rules: score >= 60, 6-month relative strength at least +40% versus SPY, no ceiling, top name each week, 10% stop, 30% target, 252-session maximum, next open, 5 bps a side.

| | 2018–2022 | 2023–2026 | Full |
| --- | ---: | ---: | ---: |
| Trades | 232 | 197 | 429 |
| Win rate | 27.6% | 32.0% | 29.6% |
| Avg win | +28.4% | +28.2% | +28.3% |
| Avg loss | -10.4% | -10.4% | -10.4% |
| Profit factor | 1.05 | 1.28 | 1.15 |
| Expectancy | +0.34% | +1.95% | +1.08% |
| t-stat | 0.30 | 1.48 | 1.24 |
| Avg hold | 51 sessions | 45 | 48 |
| Account CAGR, 1% risk, up to 6 names | +1.4% | +3.6% | +2.0% |
| Max drawdown | -15.7% | -16.3% | -16.3% |
| Signals actually taken | 114 of 232 | 123 of 197 | 234 of 429 |
| Fraction of the account in the market | 45% | 44% | 45% |
| SPY CAGR | +9.2% | +19.4% | +13.6% |
| SPY max drawdown | -33.7% | -18.8% | -33.7% |

$14,000 in the published book became about $16,650 by the end of the full window. The same dollars in SPY became about $43,700. The smaller drawdown is mostly cash. One name at a time, 1% risk, out of sample, compounded at +0.7% a year (36 trades taken, 161 skipped). At 2% risk and one slot, out of sample, it was +1.1% a year. The median trade is a full stop: -10.09% after costs. About 70% of exits are stops.

The old +6.46% per trade and +55% at one year are not in this distribution. An uncapped hold (10% stop, no 30% target, out at 252 sessions) reached +2.8% per trade in-sample (t = 1.22) and +14.3% out of sample (t = 2.94). That is the closest the book gets to a large number, it is still not +55%, the in-sample account CAGR was +5.1% against SPY's +9.2%, and the drawdown went to -25% and then -31%. The pre-set rule rejected it for the drawdown. It was not adopted after seeing that the out-of-sample CAGR (+22.9%) beat SPY. That extra return is a handful of names that were allowed to run inside a survivor universe.

## What was tested, and why it was not kept

Same exit and costs as the published rules unless noted. "Passes" means the pre-set bar on both periods. Beating SPY means the out-of-sample account CAGR. Beating momentum means the out-of-sample per-trade expectancy of a plain 6-month relative-strength sort.

| Variant | 2018–2022 expectancy | 2023–2026 expectancy | Out-of-sample CAGR | Decision |
| --- | ---: | ---: | ---: | --- |
| Published | +0.34% | +1.95% | +3.6% | Baseline. Loses to SPY. t-stats 0.30 and 1.48. |
| Drop the +40% RS floor | +1.41% | +3.67% | +5.1% | Passes the relative bar. Does not beat SPY or momentum. Floor removed so the screen matches the better of these two, and the email says it is still not an edge. |
| Add the +150% RS ceiling | +0.76% | +2.33% | +6.4% | Improvement under 1 point. Not restored. The crashing reference is gone. |
| Equal weights | -0.21% | +1.99% | +6.2% | Worse in the first sample. Weights stay as they are, without a claim that they were optimized. |
| Bollinger-width squeeze instead of ATR compression | -0.24% | +2.71% | +4.6% | Worse in the first sample. ATR compression stays. |
| Only when SPY is above its 200-day average | +0.68% | +1.09% | +2.4% | Worse out of sample. |
| SPY above both the 50- and 200-day | -0.73% | +0.70% | +3.7% | Worse in both. |
| Top 3 names | +1.09% | +1.85% | +3.7% | Not better out of sample. |
| Top 6 names | +2.48% | +1.92% | +5.7% | In-sample only. Out of sample it ties the single name. |
| Wait for a close through the 20-day high on 1.5x volume, then buy the next open | -2.80% (17 trades) | -2.84% (11 trades) | -0.8% | The "pre-breakout" filters and a breakout confirmation rarely fire together, and the few that fire lose. |
| Stop at 2 ATR, 30% target | -0.85% | +1.41% | +4.7% | Worse in both. |
| Stop at 3 ATR, 30% target | +0.79% | +4.13% | +6.6% | The first sample did not clear +1 point. Not adopted. |
| 10% trailing stop, no target | -0.52% | -0.39% | -0.8% | Negative expectancy. The trail chops the trade up. |
| 10% stop, no target, 252-session exit | +2.76% | +14.33% | +22.9% | Rejected on drawdown (-25%, then -31%). In-sample CAGR still trailed SPY. |
| Plain 6-month RS, same 10/30 exit (baseline, not a candidate) | +1.18% | +5.82% | +9.4% | Beats the score. Still loses to SPY. t = 1.00 then 4.01. The out-of-sample strength is a momentum regime, not a reason to replace SPY. |
| Median RS name in an uptrend, same exit | +2.61% | +5.05% | +5.9% | A typical uptrend stock beat the composite score. The score is not adding selection value. |
| Same RS baseline, no 30% cap | +5.39% | +31.04% | +35.9% | Out-of-sample CAGR looks extraordinary and the drawdown is -44%. In-sample CAGR was +5.1% against SPY's +9.2%. This is the survivor-and-let-it-run effect. Not a system. |
| Buy Friday's close, no costs | +0.26% | +1.90% | +3.3% | Diagnostic. Does not rescue the old claim. |
| Next open, no costs | +0.45% | +2.05% | +3.9% | Costs are worth about 0.1 point of expectancy. |
| Next open, 10 bps a side | +0.24% | +1.85% | +3.3% | Same conclusion at a harsher slippage assumption. |

Out-of-sample t-stats worth naming: published 1.48, no floor 2.76, momentum 4.01, median stock 4.09, no-target published 2.94. A t-stat above 2 on the no-floor variant is a positive average per trade. It is not a portfolio that beat the index, and a simpler sort had a higher average. Sizing at 1% of a $14,000 account puts about $1,400 into each idea (10% of the account when the stop is 10%). With that much cash on the side, a small per-trade average cannot keep up with a fully invested index.

## ORB and 0DTE

There is no credible 0DTE backtest here, and one cannot be built from the free daily and 5-minute stock bars in this repo. Historical option quotes, spreads, and theta are not in the data. `backtest_orb.py` labels a win when the stock has moved the right way by a clock time, then turns that stock move into an "option return" with delta 0.50, a premium of 1.5% of the stock, and a cap at -50% and +100%. The entry test is whether the next 5-minute bar opened within 0.2% under the first bar's high. That is not a break of the opening range. The best exit clock is chosen on the same sample. The live watchlist was then cut to ARM, COIN, AMD, MSTR, and HOOD because those tickers posted high win rates in that sample (the comments cite figures like 87.5% and 83.3%, which are single-digit trade counts), and the mega-caps were dropped for posting low ones. The email stated "70% win rate · +29% avg option return" as fact.

The live filters also do not match that script. The scanner hard-blocks VIX outside 15–25 and uses a 5-calendar-day earnings buffer. The script's `vix_ok` flag is VIX at least 15, including above 25, and the earnings window is 3 trading days. Earnings dates from the vendor are too incomplete to use as a historical filter, so this study did not pretend to.

What can be measured is the stock, open to close, after a 3–12% up gap, on liquid names in the same survivor universe.

| Sample | 2018–2022 | 2023–2026 |
| --- | --- | --- |
| All such gaps | +0.36%, n = 7,432, t = 8.3, 52% closed up | -0.28%, n = 6,580, t = -5.9, 46% closed up |
| Skip Mondays | +0.23%, t = 4.7 | -0.34%, t = -6.3 |
| VIX 15–25 | -0.42%, t = -5.6 | +0.03%, t = 0.6 |
| Skip Mondays and VIX 15–25 | -0.40%, t = -4.6 | -0.01%, t = -0.2 |
| The five-name watchlist | -0.14%, n = 179, t = -0.3 | +0.23%, n = 458, t = 1.0 |
| Watchlist plus those two filters | -1.31%, n = 64, t = -1.6 | +0.54%, n = 233, t = 1.7 |

The broad gap continuation in the first sample reversed in the second. The Monday skip made both samples worse. The VIX band that the email called an 80% sweet spot was reliably negative in the first sample and flat in the second. The five names do not show a stable open-to-close edge, and a move of a few tenths of a percent would not pay for a 0DTE call after theta and the bid-ask. Recommendation: do not trade it. The weekday job still runs so the email arrives, and the email now says it is a gap list rather than a buy instruction. Turning the schedule off is reasonable if you do not want the reminder.

The separate 0DTE scanner has the same hole. `backtest_0dte.py` calls a win a stock move larger than 0.3% from an open (or a 10 a.m. proxy) to the close. Its own optimizer prompt records a 37.2% win rate on GO signals and says that is below breakeven for a 0DTE option. Later files refit weights, a conviction cap, and a ticker list on that same output and quote 55%, 59%, and 74% win rates. Those are still stock-move wins, on the sample that chose the weights. The backtest's "overnight futures" input is the prior session's ES return, not the live overnight gap, so the test does not match the morning scan. News sentiment is forced to neutral. `latest_scan.json` contained bare `NaN` tokens, which is not valid JSON and can break the phone page; the writer now emits `null`, and the checked-in file is valid.

Recommendation for the 0DTE scanner: do not take a GO as a trade. The job still runs. The email carries that warning. Weights were not retuned, because another pass on the same definition would be more fitting, not new evidence.

## What changed in the code

- `swing_scanner.py` no longer crashes on `MAX_RS6M`, no longer requires +40% 6-month relative strength, applies the score gate before the fundamentals cutoff, and emails a research banner with the rebuilt numbers. The illustrative size is 1% of $14,000 with a 10% stop, about $1,400. The 30% figure remains on the page as an illustration, labeled as untested. The time stop matches a one-year hold. The Sunday workflow timeout is 45 minutes so a full S&P pass is less likely to be killed.
- `orb_scanner.py` no longer states a 70% win rate or a +29% option return, and it no longer tells you to buy the call.
- `0dte_scanner.py` warns that a GO is not an options backtest, and writes legal JSON.
- `morning_briefing.py` verifies TLS on the news fetch again, points the Bollinger screener at the copy in this repo, and skips that screener on GitHub Actions. The scheduled brief was calling `~/Downloads/bb_screener.py`, which does not exist on the runner, and it had certificate verification turned off.
- `backtest_swing.py` is the reproducible test. `research_output/metrics.json` and `research_output/published_trades.csv` are the numbers behind this report. Price cache stays local and is gitignored.
- `backtest_orb.py` and `backtest_0dte.py` now say, at the top, what their win rate is not.

Two Gmail addresses are hardcoded: `cwthompsonusa@gmail.com` on the swing and ORB mail, and `cole.w.thompson.01@gmail.com` on the brief, the 0DTE scan, and the exit monitor. All of them log in with the same `GMAIL_APP_PASSWORD` secret. If those are different Google accounts, one set of jobs is signing in as the wrong user. The addresses were left as they are.

## What this does not settle

Survivorship remains. A true point-in-time S&P 500 and Nasdaq-100, including names that were removed and later delisted, would be a harder test, not an easier one. The strategy already loses to SPY under the easier one. Intraday path is daily bars only, so a stop and a target on the same day are resolved in the stop's favor rather than from a tick tape. The 5 bps slippage is light for a thin name and irrelevant for SPY. There is still no option-quote history, so a 0DTE claim would need a data source this study does not have. The published-rule t-statistics say the per-trade average is compatible with zero. A later sample could come in higher or lower. It would have to beat a fully invested index after costs, on a universe that includes the losers, before this screen was a reason to put the account to work.
