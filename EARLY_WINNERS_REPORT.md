# Catching the big winners early

No. None of the six rules beat SPY, and none came close to the bar that was written down first. The least-bad book, a walk-forward that held the single feature with the best pre-year hit rate and then trailed it with a 10-week average, compounded at 13.5% from January 2018 through 1 December 2026. SPY compounded at 13.7% over the same dates. After tax the gap is wider: $11,600 against $13,600. The t-statistic on the monthly difference is 0.20. The bar, six tests, two-sided, was 2.64. There is no scanner, because nothing here is a candidate to trade.

The reason is not subtle. A stock that goes on to rise another 150% within a year is rare: 1.1% of eligible stock-weeks in the test window, and 0.26% in the training window. The single best separator in the training window, a 5% earnings gap on double volume, raised that to 1.0% in-sample and 1.7% out of sample. About 98% of those gaps were not big winners. The median gap went on to gain 25%. The median eligible stock went on to gain 23%. The rule finds a slightly fatter far tail. It does not find a book that outruns the index the money could have sat in.

Buying the leader template makes this worse, not better. Out of sample, a new 52-week high was followed by a further 150% gain less often than a random eligible stock (0.5% against 1.1%). The conjunction Cole described — a new 52-week high, six-month relative strength in the top decile, a leading sector, and an earnings gap — fired 28 times in eight years. Two of those 28 went on to gain 150%. The sleeve was in a name 38% of the time and compounded at 3.1%.

## What was frozen

The rules, the windows, and the pass test are in `research/early_preregister.py`. A hash of that file, and of the feature and backtest code, is in `research_output/early_rules.json`. That file was written after the training window had chosen the features and before any test-window equity was computed. The test did not get a vote.

A big winner is a run of at least 150% in the adjusted close inside 252 trading days. The trough is the last day at the low of that run, so a flat base is dated on the day it breaks, not on the first day the later rally happens to fall inside a one-year window. The "+25%" day is the first later close at least 25% above the trough. Runs shorter than 10 sessions, and runs of more than 20x, are dropped. The 20x cutoff is there for bad prints. It is not tight enough. The far tail of the descriptive list is discussed below.

Universe. The same point-in-time S&P 500 file as the sleeve studies, the same Yahoo prices, the same delisted-price fill, and the same splice repair. That repair replaced 2,185 bars, the same count as the last round. Of 737 names that left the index, 519 have a price and 218 do not. A name can be bought only if it was in the index that day, the raw close was at least $5, and 20-day average dollar volume was at least $10 million. Signal on the week's last close, buy the next open, 10 bp a side on stocks and 1 bp on SPY. A gap through a stop fills at the open. Tax is 29% at or under 365 days and 20% after that. Cash earns the T-bill rate. Options were not tested.

Training signals run from 2010 through the end of 2016. A signal's one-year outcome has to finish before it is allowed to choose a rule, so a December 2017 signal would have used 2018 prices. The test starts in January 2018. The training book may keep a position through 2017 and is sold at the end of that year. Walk-forward is looser, on purpose: for a year Y it re-ranks the menu on weeks whose outcome is already finished before Y, and it trades only the single best feature that year.

Six books were scored. One feature, the top two as a pair, the top three as a trio, the user-shaped conjunction, the best training entry run a second time with a 25% trail instead of the 10-week average, and the walk-forward. A rule passes only if it beats SPY before tax on the full test window, beats SPY again on a fresh $5,000 in 2018–2021 and in 2022–2026, clears the t-statistic, has at least 20 months, and leaves more money after tax than SPY. Drawdown, win rate, and how much of the profit sits in the top five trades are reported and are not gates.

Sizing is the sizing he asked for. Each entry risks 1.5% of equity. The initial stop is 2.5 times the 20-day ATR and at least 12% under the entry. At most six names, and at most a quarter of the account in one name. A wide stop and a small risk budget mean the account is not fully invested. That is the test. A fully invested version was not run after the fact.

## What a winner looks like at the start

From 2010 through 1 December 2026 the file contains 928 runs of at least 150%, in 447 names. 379 of them also cleared 200%. The median run lasted 240 trading days and was up 25% within 13 trading days. Only 282 of the 928 were eligible to buy on the +25% day: in the index, at least $5, and liquid. Three hundred of the 928 started in 2020. Of the 282 tradable +25% days, 153 were that rebound. A rule fit to "what winners look like" is mostly a rule fit to the bounce off March 2020, unless it is held to the names that were actually buyable.

At the trough, the typical run does not look like a leader. The median relative-strength percentile, among names that had one, was the 13th. The median close was 44% of the 52-week high. A new 52-week high was present in 0.6% of runs. The 50-day average was above the 200-day, with price above both, in 5% of runs. Up-volume over the prior 20 days was about half of down-volume. An earnings gap was present in 0.5%.

At the first close 25% above that trough, it still does not look like a leader. Median relative strength was the 29th percentile. The median close was 61% of the 52-week high. A new 52-week high was present in 11% of all runs and in 7% of the tradable ones. The moving-average stack was present in 17% of the tradable ones. An earnings gap was present in 4%. The median sector ETF, of the nine original SPDRs, ranked 5th or 6th. Volatility was somewhat elevated (20-day realized vol about 1.3 times the 126-day). Two of the last four weeks had closed up. The early part of the typical multi-bagger is a stock that has bounced off a low and is still well off its high.

The names he asked about are not that median. Once they were in the index, they were already leaders at the trough of the measured leg. The median is a different population, and it is the larger one.

### The four he named

Prices are the raw close. Relative strength is the six-month return against eligible S&P members that day, the same percentile the backtest uses. "Stack" means the close is above the 50-day average and the 50-day is above the 200-day.

**MU, the 2026 leg.** A separate run from the one a wide date window picks up first. Trough 20 November 2025 at $201, peak 25 June 2026 at $1,214, up 503% in 147 sessions. In the index the whole way, and liquid (about $6 billion of 20-day dollar volume). On the trough day relative strength was the 99.6th percentile, the stack was on, volume was 1.8 times the prior 50-day average, and the close was 77% of the 52-week high. The +25% day was 9 December 2025 at $252. Relative strength was the 99th percentile, the stack was on, the close was 97% of the high and not through it, and volume was 0.7 times average. No earnings gap. By 1 December 2026 the close was $732. A 25% trail off the $1,214 high would have been hit on the way down. There was also a 164% run from 15 November 2024 at $96 to 10 November 2025 at $253. That trough was the 5th percentile of relative strength, 61% of the high, stack off. Its +25% day, 17 June 2025 at $120, had reached the 93rd percentile and still was not a new high, and the averages were still not stacked.

**SNDK.** The run the file records starts 13 February 2025 at $4.50, the spinoff's first prints, and peaks 3 February 2026 at $87, up about 1,800%. It was not in the index (SNDK joins 28 November 2025) and it was under the $5 floor, so it has no relative-strength score and the book could not buy it. The tradable leg is later and smaller. Trough 6 March 2026 at $66, in the index, relative strength at the top of the membership, stack on, close at 73% of the high. The +25% day was 13 March at $83, still not a new high, volume in line with the 50-day average. The close reached $292 on 25 June 2026 and was $94 on 1 December. The one-year window from the March trough had not finished, so this run is marked open. The giveback is in the price anyway.

**PLTR, 2023–2024.** Trough 26 September 2023 at $13.96, +25% on 9 October at $17.61, peak 23 September 2024 at $37.95, up 172%. The peak day is the day it joined the S&P 500. The whole run was outside the book. At +25% the stack was on, the sector ETF (technology) ranked first of the nine, volume was 1.7 times average, up-volume was ahead of down-volume, and the close was 87% of the 52-week high. It was not a new high and it was not an earnings gap. The tradable sequel starts 1 October 2024 at $36, a week after inclusion, with relative strength at the 99.6th percentile and the stack on. The +25% day was 5 November 2024 at $51: a new 52-week high and a new three-year high, relative strength at the top, volume 3.5 times average, stack on. That leg reached $187 on 2 October 2025, up 413%. This is the one run in the set that actually looks like the template, and it starts after the index has already let the stock in.

**TSLA, 2020.** Trough 18 March 2020 at $24.08, the split-adjusted Covid low. +25% six days later at $33.67. Peak 26 January 2021 at $294, up about 1,100% in 216 sessions. Dollar volume was about $12 billion, so the $10 million filter was not the obstacle. Membership was. TSLA joined the index on 21 December 2020, around $217, near the end of the run. On the trough day the close was 37% of the 52-week high and under the 50-day average (the average was near $44). On the +25% day it was still 48% below the high, still under the 50-day, and up-volume was still the minority. There is no relative-strength percentile because the stock was not eligible. Two later runs, after it was in the index, were ordinary by this file's standard: about 169% from December 2022 and about 165% from February 2024.

### Other runs, the ones a buy order could have reached

The largest ratios in the raw list are not these. Several are penny prints on reused tickers (a few cents to a few dollars in a month) that the splice repair does not touch, because the new level stays and the repair only replaces a print that the surrounding volume disagrees with. The backtest never saw them. They fail membership, the $5 floor, or both. Restricting to a +25% day that was in the index and at least $5, the largest completed runs are:

| Name | Trough | Peak | Gain | Days | In the index at the trough |
| --- | --- | --- | ---: | ---: | --- |
| WDC | 4 Apr 2025 at $31 | 8 Apr 2026 at $339 | 1014% | 252 | yes |
| VIAC | 23 Mar 2020 at $11 | 22 Mar 2021 at $100 | 815% | 251 | yes |
| STX | 8 Apr 2025 at $67 | 10 Apr 2026 at $503 | 666% | 252 | yes |
| CPRI | 18 Mar 2020 at $8 | 15 Mar 2021 at $57 | 653% | 249 | yes |
| FCX | 18 Mar 2020 at $5 | 22 Feb 2021 at $38 | 617% | 234 | yes |
| MU | 20 Nov 2025 at $201 | 25 Jun 2026 at $1,214 | 503% | 147 | yes |
| PLTR | 1 Oct 2024 at $36 | 2 Oct 2025 at $187 | 413% | 251 | yes |
| NVDA | 26 Oct 2023 at $40 | 21 Oct 2024 at $144 | 256% | 247 | yes |

WDC, STX, and MU are the same storage and memory complex. They were leaders, they were liquid, and they were in the index. NVDA's +25% day, 20 November 2023 at $50, was a new 52-week high and a new three-year high, relative strength at the 99.8th percentile, stack on, on ordinary volume. VIAC's run off the 2020 low is in the file and was a member; a ratio that large on a media name is a number to treat carefully, and it is one name in a year when 153 of these rebounds were buyable. SMCI's run from March 2023 at $9, up about 1,200%, was before it joined the index. The later, tradable SMCI run was 167% from November 2024.

The household names, once they qualify, sit at the top of the relative-strength list. The other 250 tradable +25% days mostly do not. A rule that buys "RS at the 90th percentile" is buying the household shape. The next section is what that purchase actually returns.

## Precision, which is the control

Every feature below was scored on eligible stock-weeks only. A "winner" here means the max close over the next 252 sessions was at least 150% above the signal close. That is a harder question than "did this stock, somewhere in its past, have a big run." It is the question a buy order faces. The training window is 2010–2016. The test window is 2018 through the last week whose one-year outcome had finished by 1 December 2026. Lift is precision divided by the base rate.

| Feature | Train signals | Train precision | Train lift | Test signals | Test precision | Test lift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earnings gap, 5% on 2x volume | 688 | 1.0% | 3.8 | 1,296 | 1.7% | 1.5 |
| Volume at least 2x the 50-day | 8,263 | 0.5% | 1.7 | 13,230 | 1.4% | 1.3 |
| Volatility expanding | 24,207 | 0.4% | 1.6 | 31,831 | 2.0% | 1.7 |
| Relative strength ≥ 90th | 15,870 | 0.3% | 1.3 | 20,026 | 2.0% | 1.8 |
| Analyst upgrade, last 20 days | 6,345 | 0.2% | 0.9 | 12,573 | 1.9% | 1.7 |
| Up-volume / down-volume ≥ 1.5 | 40,472 | 0.2% | 0.9 | 50,259 | 0.9% | 0.8 |
| On-balance volume above its average | 93,261 | 0.2% | 0.8 | 115,053 | 1.0% | 0.9 |
| Three of the last four weeks up | 59,770 | 0.2% | 0.8 | 73,282 | 1.0% | 0.9 |
| Sector ETF in the top two | 22,162 | 0.1% | 0.5 | 35,781 | 1.4% | 1.3 |
| New 52-week high | 6,435 | 0.1% | 0.5 | 6,538 | 0.5% | 0.5 |
| 50-day above the 200-day, price above both | 73,359 | 0.1% | 0.4 | 77,349 | 0.7% | 0.6 |
| New three-year high | 5,032 | 0.0% | 0.2 | 5,313 | 0.5% | 0.4 |
| Base rate | 161,101 | 0.26% |  | 198,752 | 1.13% |  |

The training window ranked the earnings gap first, then double volume, then volatility expansion. New highs, the moving-average stack, and a leading sector ranked at the bottom, with lift below 1. They were more common in the stocks that did not go on to gain another 150% than in the ones that did. That ranking is what the rules used. Relative strength's out-of-sample lift (1.8) is a bit higher than the earnings gap's (1.5). The rule was not switched. A lift of 1.8 on a 2% hit rate is the same size of edge the earnings gap had, and the earnings gap's book lost.

The conjunctions, which looked tighter in-sample, broke. Earnings gap and double volume together: train precision 2.0% (five winners in 247 signals), test precision 0.8% (three winners in 395), lift 0.7. Adding volatility expansion made the test hit rate 0.5%. The user-shaped rule had 22 training signals and zero winners. It had 28 test signals and two winners. Median forward gain on those 28 was 34%, against 23% for the base. Two dozen samples can do that. The sleeve those signals produced did not.

Recall, the other half of the trap. Of 238 tradable test runs, the earnings gap was true on some eligible week between the trough and the +50% day in 23 runs, about 10%. The user-shaped rule was true in 2, under 1%. The walk-forward flag, which for 2022 onward is "volatility is expanding" and is true of a large fraction of the universe, caught 61 of the 238, about 26%, and also fired on 15,444 stock-weeks of which 1.4% were winners. Catching a quarter of the winners by buying a common condition is not selection.

Matched controls on the week of a named +25% day tell the same story at the size of one week. The week MU first closed 25% above the November 2025 low, one other eligible name had an earnings gap. It did not go on to gain 150%. The week of PLTR's October 2023 +25% day, the same. The week of TSLA's March 2020 +25% day, the same.

Analyst upgrades and the earnings dates are whatever Yahoo still serves. The earnings file has 57,880 rows across 686 names, and 5,064 of those reaction sessions actually gapped 5% on double volume. Upgrades with action "up" are 10,598 rows across 402 names, and the history is thin before 2012. Estimate revisions, as distinct from a rating action, are not in the feed. A current fundamental snapshot was not used. Sector labels are today's Wikipedia page, so a removed company has no sector and cannot pass the sector filter. Real estate and communication services are unmapped, because those sector ETFs were not in the original nine. The same limits as the last round. They did not create a winner.

## The six books, 2018–2026

$5,000 in SPY became about $15,700 before tax and $13,600 after tax, and fell 34%. The t-statistic is on monthly sleeve-minus-SPY. The critical value is 2.64.

| Rule | CAGR | vs SPY | Worst decline | Years lagged | t | After-tax wealth | Win rate | Avg win | Avg loss | Top 5 / net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Walk-forward, 10-week average | 13.5% | −0.2 | −22% | 4 of 9 | 0.20 | $11,589 | 49% | +20% | −10% | 48% |
| Earnings gap, 10-week average | 9.2% | −4.6 | −29% | 6 of 9 | −0.84 | $8,884 | 51% | +15% | −9% | 67% |
| Earnings gap, 25% trail | 7.7% | −6.0 | −22% | 6 of 9 | −1.50 | $8,531 | 43% | +50% | −14% | 91% |
| Gap and 2x volume, 10-week average | 6.4% | −7.3 | −30% | 7 of 9 | −1.35 | $7,501 | 47% | +16% | −9% | 91% |
| Gap, 2x volume, vol expansion | 4.3% | −9.5 | −27% | 7 of 9 | −2.01 | $6,546 | 50% | +13% | −10% | 108% |
| New high, RS ≥ 90, leading sector, gap | 3.1% | −10.6 | −10% | 7 of 9 | −2.00 | $6,085 | 39% | +20% | −9% | 322% |
| SPY | 13.7% |  | −34% |  |  | $13,593 |  |  |  |  |

Halves, each restarted at $5,000. Every book lost 2018–2021, when SPY compounded at 17.4%. The walk-forward's 11.6% in that half is the earnings-gap book, because that was the feature it selected every year through 2021. From 2022 on, SPY compounded at 10.8%. The walk-forward, now trading volatility expansion, compounded at 14.9% and its after-tax wealth in that half was $8,300 against SPY's $7,600. The earnings gap with the 25% trail compounded at 10.9%, a rounding-error lead in one half. Neither half-lead survives the other half, the full window, or the t-statistic. A lead in the half that includes 2022's bear market and the 2025–26 storage rally is the kind of lead the last round already refused to certify.

The 25% trail is the fat-tail exit. It did what it was built to do. Average hold went from 71 days to 291. The average winner went from +15% to +50%. The average loser was −14%, against an initial stop of 20%, because some exits were gaps through the stop. Win rate fell to 43%. Five trades were 91% of the net profit and 54% of the gross profit. Giving the tails room concentrated the result in a handful of names and still left $5,000 at $9,700 before tax, against $15,700 in SPY. The 10-week average cuts the tails off (average winner +15% to +20%) and is in a name almost every day. That book also lost. Top five trades were 48% of the walk-forward's net profit and 20% of its gross profit, so that one is not a single-lottery-ticket result. It is a book of ordinary swings.

The user-shaped rule's top five trades were more than three times its net profit, which means the rest of the trades lost more than the account made. Thirty-one round trips. After tax, $6,100 against $13,600. The shallow 10% decline is the cash.

Training-window compound returns, which chose the percent-trail's entry and nothing else: earnings gap 7.3%, gap plus double volume 7.0%, the three-feature version 4.9%, the user-shaped rule 1.1%. SPY's adjusted close, with no costs, compounded at 13.6% from 4 January 2010 through 29 December 2017. The training books were not hiding an in-sample win.

Walk-forward years against SPY: behind in 2019, 2021, 2023, and 2025. Ahead in 2018, 2020, 2022, 2024, and the partial year through 1 December 2026. The 2026 lead is real in this path (+29% against +9%) and it is one year, inside a rule that had already been picked.

## The least-bad rule, exactly

This is the walk-forward. It lost. It is here so the test can be read.

Once a week, after the last close, for calendar year Y:

1. Rank the frozen menu on week-ends from 2010 onward whose 252-session outcome is fully known before 1 January of year Y. Keep a feature only if it fired on at least 150 of those stock-weeks. Take the one with the highest precision divided by the base rate.
2. In 2018, 2019, 2020, and 2021 that feature was the earnings gap. From 2022 through 2026 it was volatility expansion: 20-day realized volatility at least 1.25 times 126-day realized volatility.
3. Among names in the S&P 500 that day, priced at $5 or more, with 20-day average dollar volume of at least $10 million, keep those with the feature.
4. Rank them by six-month relative strength. Hold at most six. Skip a name already held. Risk 1.5% of equity on the new name. The initial stop is 2.5 times the 20-day ATR under the entry open, and at least 12% under it. A stop wider than 80% is skipped. A ticket under $100 is skipped. At most a quarter of the account in one name.
5. Buy the next session's open. Assume 10 bp of slippage and no commission. Cash earns the T-bill rate.
6. The stop is resting. A gap through it fills at the open. After ten weekly closes in the trade, the stop becomes the higher of the initial stop and the average of the last ten weekly closes, updated once a week. There is no profit target. A name whose price ends is sold at the last close.

Checked after the week's last close, tickets on the next open, six names, the $5,000 is the whole sleeve. In the test that book lagged SPY in four of the nine years and turned $5,000 into about $15,500 before tax. The same money in SPY became about $15,700. After tax, $11,600 against $13,600.

The single rule the training window would have handed him, without the yearly re-rank, is steps 3 through 6 with the feature fixed as the earnings gap: the reaction session gaps up at least 5% on at least twice the prior 50-day volume, and the flag stays on for five sessions. The reaction session is the announcement session when the New York timestamp is before 16:00, and the next session when it is 16:00 or later. That book compounded at 9.2% and lagged in six of the nine years.

## What this does not claim

The 218 missing delistings are still missing. A winner study is less hurt by missing bankruptcies than a loser study was, and it is hurt by missing names that were bought out on the way up. Pre-inclusion history of names that later joined the index is in the price file, which is why TSLA's 2020 run and PLTR's 2023–24 run can be described. It is not in the book, because buying them before inclusion would mean knowing they would join. The extreme 15x and 20x ratios on names that were not members, several of them at prices under a dollar, are not treated as trades. Yahoo's earnings calendar is the calendar it serves now, not a vintage file, and a scheduled date past the sample was ignored. Sector membership for a company that has since been removed is blank.

None of those limits created a passing result. The feature that best separated winners from the stocks that merely looked like them, in the years that were allowed to choose, raised a 0.26% base rate to 1.0%. Out of sample it raised a 1.1% base rate to 1.7%. Riding those signals with a wide stop and no profit target, at a size that risks 1.5% a name, did not beat the index. The version that let winners run for most of a year made its money from five trades and still finished behind. The version that demanded a new high, elite relative strength, a leading sector, and an earnings gap almost never fired, and the account sat in cash.
