# The small-cap profile does not beat SPY

The traits in `TOP_GAINERS_REPORT.md` were read off the 2016–2026 winners and then counted. This file buys those traits, in a $5,000 equal-weight book, and asks whether the book beats SPY, IWM, and a random book of eligible small caps. It does not. All eight pre-registered books finished behind SPY on pre-tax CAGR, behind SPY after tax, and far under the multiple-testing bar. The years the traits were fit on are the only years that could be run. That is the result.

## What was frozen first

`research/profile_preregister.py` was committed before any of these portfolio returns were computed. The hash of that file is stored in `research_output/profile_metrics.json`. Eight books. Every book requires all four traits: market cap under $2 billion, 63-day volatility at least 60%, the close at least 30% under the 252-day high, and annual revenue growth of at least 20% on the last SEC filing dated before the signal. The variations are a pharma exclusion (SIC 2833–2836), a trend filter (close above the 50-day average), and the calendar. One set rebalances on the first open of January. The other rebalances on the first open of each quarter. At most 15 names, equal weight, fractional shares. If more than 15 pass, keep the highest revenue growth, then the highest volatility, then the ticker. If fewer pass, hold those and leave the rest in T-bills.

The signal is the period's last close. The fill is the next open. Slippage is 50 bp a side when 20-day dollar volume is at least $50 million, 75 bp from $10 million up to that, and 100 bp below $10 million. SPY and IWM pay 1 bp. A hold of 365 days or less is taxed at 29%. A longer hold, and the benchmarks' final sale, are taxed at 20%. A name that stops printing is sold at the last close. If that close does not exist, the position is written off. Cash earns the T-bill rate.

The pass bar applies to the out-of-sample window only, and every gate is required. Pre-tax CAGR above SPY, above IWM, and above the matched random book, on 2010–2015 and again on 2010–2012 and 2013–2015, each half restarted at $5,000. Monthly t-stat of sleeve minus SPY at least 2.73, which is the two-sided 5% Bonferroni critical value across the eight books, on at least 20 months. After-tax terminal wealth above SPY. Drawdown, the worst year, the hit rate of round trips that gained 100% or more, and the share of net dollar profit in the five most profitable tickers are reported and are not gates. A book that cleared every number would still be reported as "not confirmed: survivor tape."

One coding error was fixed before the table below. A quarterly SEC cover fact often files shares outstanding as 0, while the same document repeats the real count on an earlier period. The first pass took the 0, computed a cap of $0, and treated $0 as under $2 billion. Names such as Pinterest and Hims entered the small-cap book on that path. A share count of zero does not exist for this test. The numbers below use the latest positive count filed before the signal. The traits, the costs, the fifteen-name limit, and the pass bar were left as registered.

## The tape, and the holes

Same universe as the top-gainer report. Nasdaq-trader common stocks on Nasdaq, the NYSE, and NYSE American, plus 507 former S&P 500 tickers. 7,420 names were requested. The 2014–2026 price file has at least one bar for 6,956 of them. The year-by-year screen in that report could score 5,961. In this run, 3,880 names clear the $5 price and the size test on at least one signal date.

The listing list is December 2026. A small cap that died and was never in the S&P is absent. The 507 former S&P names are the only deliberate delisted supplement, and they are former index members. The dead small caps this book would have bought are still missing. A long-only backtest on that tape is biased up. Names that never appear are not handed a fake −100% entry. They are the hole.

A filing counts only when its filing date is before the signal date. Revenue growth is the same annual year-over-year definition as the descriptive report, and a rate whose absolute value is 10 or more is dropped as a broken tag. Two facts inside that definition move the holdings.

Filana's revenue tag with the most historical rows, `SalesRevenueNet`, stops in 2013. The growth rate stays at +278% on every later signal. The rank key is highest revenue growth, so Filana entered the January book in 2021, 2022, 2023, and 2024. It is the largest dollar contributor to the plain annual book, +$7,127 on a $5,000 start. The +278% is that 2013 tag, still being used as the rank key.

Bloom Energy's last positive share count in this extract, until a filing dated July 2026, is about 10.5 million shares from 2018. Later quarterly facts until then are zeros and are ignored. The cap test treated Bloom Energy as a small cap across the whole sample. It remains in the top five of several books.

A check that was not turned into a rule: on the December signals, 249 of the 20,085 rows with a computed cap under $2 billion had fewer than one million shares while the stock traded at $10 or higher and at least $20 million a day. That is half a percent. After dropping zero counts, every holding in these books has a computed cap above zero and under $2 billion. A large company with a badly small share count can still land in the random book. Those slots are not what the profile's result hangs on.

## 2005–2009 cannot be tested. 2010–2015 was not run.

The SEC financial-statement data sets that carry a point-in-time revenue figure begin in 2009. A January rebalance in 2005, 2006, 2007, 2008, or 2009 has no revenue-growth filing dated before that morning. No proxy was put in its place. Those five years are untested.

2010–2015 has filings. It does not have a usable price tape. Yahoo rate-limited the 2004–2014 download. The early file contains 1,278 tickers, 17% of the 7,420, and all 1,278 of them also have bars in the 2014–2026 file. The early file is older history for names that survived. It contains no extra dead companies. What each December signal actually held:

| Signal | Names with a bar | Passed price and size | Of those, with a revenue figure |
| --- | ---: | ---: | ---: |
| 2009-12-31 | 1,077 | 282 | 5 |
| 2010-12-31 | 1,129 | 349 | 98 |
| 2011-12-30 | 1,152 | 366 | 165 |
| 2012-12-31 | 1,202 | 411 | 212 |
| 2013-12-31 | 1,250 | 475 | 232 |
| 2014-12-31 | 3,081 | 1,346 | 648 |

December 2014 sits on the full tape, which starts in June 2014. It is a different universe from the five rows above it. The pre-registered floor is a median of 40 names with a revenue figure. The median of these six rows is 188, and it clears 40 because the full-tape row pulls it up. Scoring 2010–2015 on that mix would treat a rate-limit fragment as the listed universe. It was not scored. There is no out-of-sample number.

## 2016–2026, which is in sample

The book buys at the 4 January 2016 open and is marked at the 30 November 2026 close, the last SPY session in the benchmark file. $5,000, pre-tax, nothing added. SPY compounded at 14.4% to $21,733, with a drawdown of −33.7%, a worst year of −18.2% in 2022, and $18,384 after tax. IWM compounded at 10.0% to $14,174, with a drawdown of −41.1%, a worst year of −20.5% in 2022, and $12,338 after tax. The t-stat is the mean monthly excess over SPY divided by its standard error, on 130 months. The bar for eight tests is 2.73.

| Book | CAGR | Ends at | Max DD | Worst year | t vs SPY | After tax | Names | Doubles | Top 5 / net |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: |
| Annual, all four traits | 10.8% | $15,289 | −84% | 2022 −65% | 0.63 | $10,136 | 11 | 14.4% of 97 | 1.82 |
| Annual, no pharma | −2.2% | $3,945 | −86% | 2022 −68% | −0.56 | $3,366 | 6 | 9.0% of 78 | net loss |
| Annual, above the 50-day | 5.3% | $8,803 | −94% | 2022 −68% | 0.08 | $7,605 | 3 | 11.1% of 45 | 3.03 |
| Annual, no pharma, above the 50-day | 10.4% | $14,684 | −62% | 2021 −23% | 0.18 | $11,585 | 1 | 10.5% of 38 | 1.39 |
| Quarterly, all four | 7.5% | $10,998 | −78% | 2022 −51% | 0.44 | $8,391 | 13 | 5.1% of 297 | 2.16 |
| Quarterly, no pharma | −7.0% | $2,268 | −88% | 2022 −56% | −0.90 | $2,171 | 9.5 | 5.6% of 270 | net loss |
| Quarterly, above the 50-day | 11.3% | $16,074 | −89% | 2022 −62% | 0.66 | $12,434 | 3 | 4.2% of 192 | 3.97 |
| Quarterly, no pharma, above the 50-day | 4.6% | $8,146 | −74% | 2026 −58.5% | 0.10 | $6,035 | 2 | 3.1% of 161 | 6.41 |
| Random eligible small caps, annual | 9.7% | $13,680 | −45% | 2018 −23% | −0.22 |  | 15 | 5.6% of 160 | 1.17 |
| Random eligible small caps, quarterly | 15.5% | $24,072 | −39% | 2025 −18% | 0.69 |  | 15 | 1.1% of 641 | 0.60 |
| SPY | 14.4% | $21,733 | −34% | 2022 −18% |  | $18,384 |  |  |  |
| IWM | 10.0% | $14,174 | −41% | 2022 −20% |  | $12,338 |  |  |  |

"Names" is the median count held at a rebalance. The registered size was 15. The plain annual book held 15 names in four of eleven Januaries and held none in January 2018. The trend books held a median of one to three names. The annual trend book was in T-bills for 2016 through 2019, and those years are +0.3% to +2.1%, which is bill interest. Requiring a close above the 50-day on top of a close 30% under the high leaves almost nothing. The rule then holds the few names that pass. For those four books the sleeve is mostly cash.

"Doubles" is the share of completed round trips, including the final mark, that gained 100% or more. "Top 5 / net" divides the dollar profit of the five tickers with the largest total profit by the book's net dollar profit. A ratio above 1 means those five made more than the whole book and the other names, taken together, lost money. On the quarterly trend book the top five (PRAX, CRIS, IONQ, TWST, TLRY) made about $43,100 and the net was $10,861, so the other 187 round trips lost the difference. That book's 2020 was +358%. Its t-stat against SPY is 0.66.

The annual random book is one path from numpy's Generator, seed 20160302, drawn in rebalance-date order from the tradable screen with cap under $2 billion. It compounded at 9.7%. The plain annual profile compounded at 10.8%. IWM compounded at 10.0%. The profile, the random small caps, and the small-cap index landed in the same place, and SPY landed higher. The quarterly random book compounded at 15.5%, with a t-stat of 0.69. That path is the control. It is outside the family of eight, it is one seed, and the tape is missing the dead small caps. The profile had to beat it. The quarterly profile books, at 11.3%, 7.5%, 4.6%, and −7.0%, did not.

Dropping pharma made both calendars worse. The annual ex-pharma book ended at $3,945 pre-tax and $3,366 after tax. The quarterly ex-pharma book ended at $2,268 pre-tax and $2,171 after tax. The descriptive winners were often drug companies. Taking those SIC codes out took out names that had paid, and the book that remained lost money.

Applied to this in-sample window, which is a weaker question than the registered bar, every family book still fails. None has a CAGR above SPY. None finishes above SPY's $18,384 after tax. The highest t-stat is 0.66, against a bar of 2.73. The out-of-sample gates were not computed, because that window was not run. The survivor-tape gate was already going to block a confirmation. Nothing here is close to a pass.

There is no scanner. The frozen rules are in `research/profile_preregister.py`. The holdings and the year-by-year returns are in `research_output/profile_metrics.json`.
