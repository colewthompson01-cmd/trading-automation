# Round 3: the swing book, and the other stock anomalies

None of the eight rules beat SPY. Confidence is none for every one of them. The least-bad of this round, a stricter version of the published swing screen, compounded at 11.0% from January 2016 through 30 November 2026. SPY compounded at 14.4% over the same dates. The stricter screen also lost in 2016–2019 (9.0% against 14.8%) and in 2020–2026 (9.7% against 14.1%), and it finished behind after tax ($11,600 against $18,400). There is no scanner script, because nothing in this round is a candidate to trade.

The strongest dollar result anywhere in this file is still the monthly industry-momentum sleeve from the section below: 21.7% against 14.4%, t = 1.14, and a loss to SPY in the prior decade. That one was not retested here. It remains unconfirmed.

## What was frozen

Eight rules, written in `research/sleeve2_preregister.py` before the run. The bar is the same shape as the sleeve study, with the critical value recomputed for eight tests: a two-sided 5% Bonferroni t-statistic of 2.73 on monthly sleeve-minus-SPY. A pass also needs a higher compound return than SPY out of sample, the same in both halves, at least 20 months, and more money after tax. A rule that beats SPY on the point estimate in both halves and after tax, but misses the t-statistic, would have been called low confidence. None got that far. Drawdown is reported and is not a gate. The model has one extra gate: it also has to beat the plain swing score out of sample.

Universe. In the S&P 500 on the signal date, price at least $15, 20-day average dollar volume at least $10 million. Membership is the same point-in-time file as the section below. Of 737 names that left the index, 218 still have no price. Signal on the week's or month's last close, buy the next open, 10 bp a side on stocks and 1 bp on SPY. Tax is 29% on holds of 365 days or less and 20% after that. The sector filter uses today's Wikipedia industry labels, so a removed company cannot be picked by that filter. That bias did not create a winner. This round's results lost anyway.

A first pass of the swing book compounded at 69% a year in 2004–2015. That number was a bad Yahoo history, not a strategy. The symbol CBE alternates, in the raw file, between the real ~$60 stock and a thin ~$1 print. Buying the $1 open and selling the $60 open the next day is not a fill. Those bars were repaired before this table: a print more than 4x away from the last good adjusted close is replaced with that close when the volume-weighted price over the next two weeks still agrees with the old level. A split that moves only the raw price is left alone. A delisting that stays, including Mylan's last print and First Republic's, is left alone. 2,185 bars were replaced. The rules were not changed. SPY's out-of-sample compound return is still 14.4%, which is the check that the repair did not touch the benchmark.

## The eight, 2016–2026

$5,000 in SPY became about $21,700 before tax and $18,400 after tax, and fell 34%.

| Rule | CAGR | vs SPY | Worst decline | Months ahead | t | After-tax wealth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Swing, plus sector, rank, tightness, volume | 11.0% | −3.4 | −30% | 46% | −0.60 | $11,553 |
| Momentum, above the 200-day, vol at or below the median | 10.6% | −3.9 | −35% | 45% | −0.81 | $11,171 |
| Five lowest 63-day volatilities | 8.8% | −5.6 | −17% | 44% | −1.41 | $9,699 |
| Published swing score, point-in-time universe | 8.8% | −5.6 | −35% | 48% | −1.00 | $9,806 |
| Earnings beat of 5% or more, held 15 sessions | 8.0% | −6.4 | −42% | 42% | −1.05 | $8,993 |
| SPY, November through April | 7.3% | −7.2 | −34% | 30% | −2.43 | $8,736 |
| Walk-forward gradient boosting on the swing features | 6.9% | −7.5 | −42% | 43% | −0.93 | $7,903 |
| Swing score, plus a 20-day dead-money exit and one pyramid | 3.2% | −11.2 | −49% | 42% | −1.85 | $6,210 |
| SPY | 14.4% |  | −34% |  |  | $18,372 |

## The swing book

The published score still has the shape from the first audit. Out of sample, 266 round trips, 40% of them winners. The average winner was +22%. The average loser was −10%. The median trade was a stop, −10%. The 90th percentile was the +30% target. A few gaps went a little past it; the largest closed trade was +39%. That is the fat right tail. It is capped, on purpose, by the resting target. Profit factor on those trades is about 1.4. The sleeve those trades sat in compounded at 8.8%, because the winners are a 30% gain on one of five names, the hold is about 70 trading days, and SPY was rising during the same holds. A book of capped winners and full-size losers does not outrun an index that compounded at 14%.

The stricter entry (top two sectors by six-month ETF return, 6-month relative strength in the top 20% of members that day, within 20% of the 252-day high, a 20-day high-low range no wider than 25% of price, and volume at least 1.2 times the prior 50-day average) raised the sleeve from 8.8% to 11.0% and cut the worst decline from 35% to 30%. It did not raise it past SPY. It lost the prior decade as well, −1.6% against SPY's 7.3%, so the out-of-sample gap is not a reversal of an in-sample win. It lagged in 2016, 2018, 2019, 2020, 2021, 2023, 2024, and 2025. It led in 2017, 2022, and the partial year through November 2026. The worst month against SPY was about −17 percentage points. One hundred ninety-five trades, 44% winners, the same +21% / −10% shape.

The exit experiment went the other way. Selling a name that is not above its entry after 20 sessions, and adding half the original share count the day after a close 10% above the entry, with the stop left on the original entry, compounded at 3.2%. The win rate fell to 26%. The average trade was slightly negative. Cutting the names that have not moved, and adding size in front of a stop that does not move up, spends the right tail. That was the part of the original screen that was doing the work, and it was not enough work.

The model is a gradient-boosting regression with the depth, the tree count, the learning rate, and the leaf size fixed in the preregister. No search. Each year it trains only on rows whose 20-session label has already ended before that year, and it ranks the names the plain swing screen would have allowed. Out of sample it compounded at 6.9%, which is behind the plain score's 8.8% and behind SPY. The extra gate fails. In-sample it compounded at 1.4% against the plain score's 7.0%. It did not find a ranking the score had missed.

## The other anomalies

A beat of at least 5% with a positive reaction day, bought at the next open and held 15 trading days, is the post-earnings drift without the "already fallen" filter from the last round. Seven hundred forty-six out-of-sample trades, 56% winners, average trade +0.6%. The sleeve compounded at 8.0%. The drift is a small positive number on the trades. It is not a five-name book that beats the index the money could have sat in.

The five lowest-volatility names, refreshed monthly, fell only 17%. That is the low-volatility result people remember, and it is also why the compound return is 8.8%. The 2016–2019 half was 15.8% against SPY's 14.8%. From 2020 on it was 5.0% against 14.1%. The anomaly's own recent decade is the one where it lost to the index, and that is the decade in this window.

Owning SPY from the first session of November through the first session of May, and bills otherwise, compounded at 7.3%. The t-statistic on the monthly gap versus owning SPY the whole time is −2.43. In this window the summer months paid. The rule is in the market about half the time, so part of the gap is cash. It is not a calendar trade for a sleeve whose alternative is the index he already holds.

The price-based "quality" book — above the 200-day average, 63-day volatility at or below that day's median, top five by six-month return — compounded at 10.6%. It lost 2016–2019 by a wide margin (5.2% against 14.8%) and almost tied from 2020 (13.7% against 14.1%). Accounting quality was not used. A current profit margin would have been a look ahead.

## What this round did not test

Russell 1000 membership, historical short interest, accounting quality, and IPO or spinoff dates. No free point-in-time file for those was in hand, and a current fundamental snapshot would look ahead. A basket of today's crypto-linked stocks was written down as a description, not a test, and it was not run. Options were not reopened. The Black-Scholes replay in the section below turned the industry-momentum sleeve from a paper gain into about $520. A live-quote options test over February 2024–November 2026 was already Cole's result going into this round; this file does not re-derive it.

## The least-bad rule, exactly

This is the stricter swing screen. It lost. It is here so the test can be read, not so it can be turned on.

Once a week, after the last close:

1. Start from names in the S&P 500 that day, priced at $15 or more, with 20-day average dollar volume of at least $10 million.
2. Keep a name only if the close is above the 200-day average, the 50-day is above the 200-day, 14-day RSI is under 68, the 20-session return is under 15%, and the published score is at least 60. The score is 25% the 50/200 spread, 20% six-month return versus SPY, 20% how quiet the last 20 sessions were, 15% ATR compression, 10% the RSI zone, and 10% one-year return versus SPY.
3. Also require all of: the stock's sector ETF is one of the top two of XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY by 126-day return; six-month relative strength is in the 80th percentile or better of members that day; the close is at least 80% of the 252-day high; the 20-day high-low range is at most 25% of the price; today's volume is at least 1.2 times the prior 50-day average.
4. Rank what remains by the published score. Hold at most five. Split whatever cash is free equally across the new names. Leave a name that is already held at its current size.
5. Buy the next session's open. Assume 10 bp of slippage and no commission.
6. The stop is 10% under the entry open and the target is 30% over it, both resting. A gap through the stop fills at the open. A bar that trades both the stop and the target is a stop. If neither has hit after 120 sessions, sell the next open.

Checked on a Sunday, tickets on Monday's open, five names, the $5,000 is the whole sleeve. In the test that book lagged SPY in eight of the eleven years and turned $5,000 into about $15,600 before tax. The same money in SPY became about $21,700.

# The five-name sleeve

He already holds the index. This section is only the active book: $5,000, five names (six for the industry rule), asked to beat SPY on its own compound return. A smaller drawdown was not the test. The rules were written in `research/satellite_preregister.py` before this run. Ten of them were scored. The bar was: higher compound return than SPY out of sample, the same in both 2016–2019 and 2020–2026, a t-statistic on the holding-period excess that clears a 10-test bar of 2.81, enough holds to compute that statistic, and more money after tax than SPY. None cleared it.

The one that finished ahead on the dollars is monthly industry momentum. From January 2016 through 30 November 2026, $5,000 in that sleeve became about $42,600 before tax and about $24,600 after tax. The same $5,000 in SPY became about $21,700 before tax and about $18,400 after tax. The sleeve's worst decline was 33%, against 34% for SPY. It beat SPY in both halves of the window. It lagged SPY in 5 of the 11 years and in 48% of the months. The t-statistic on the monthly excess is 1.14. From 2004 through 2015 the same rule compounded at 6.4% against SPY's 7.3%. A lead that shows up in one decade, misses the previous one, and is one standard error wide is not an edge this file will certify. The stock list also cannot include a company that has been removed from the S&P 500, because the sector label comes from today's Wikipedia page. That bias points the same way as the result.

Expressing that same sleeve with 105-day, 0.70-delta calls, priced by Black-Scholes, lost money. $5,000 became about $520. The pricing is a model, not a quote. The detail is below.

## What was frozen

Universe. A name can be bought only if it was in the S&P 500 on the signal date. Membership is the free point-in-time file that runs from 1996 through August 2026 (the Clenow history plus later updates). Price at least $5. Twenty-day average dollar volume at least $10 million. Signal on the period's last close, buy the next session's open. Slippage 10 bp a side on stocks, 1 bp on SPY. If the price series ends during a hold, the position exits at the last close.

Prices. Yahoo for every name it still has. A free daily file of S&P prices that includes delisted names fills the rest, through 2024. Of 737 names that left the index, 519 have a price and 218 do not. The missing 30% are the hole. They are mostly the bankruptcies and the take-unders Yahoo dropped. A loser strategy that cannot see them is biased up. The reversal tests still include the 519.

Sector labels exist only for names on the current Wikipedia table. Real estate and communication services are left out, because those sector ETFs were not in the original nine. Industry momentum, the breakout rule, and the fresh-cross rule therefore cannot pick a company that has since been removed. Reversal, insider, earnings, and upgrade rules can, when a price exists.

"Oversold quality" was not tested. A current profit margin or a current ROE is a look into the future. No fundamental ratio enters a signal.

Tax. A hold of 365 days or less is taxed at 29%. Longer holds, and SPY's final sale, are taxed at 20%. Dividends sit inside the adjusted price and get taxed when the shares are sold. That is harsher on a book that turns over every month than on SPY, which is the direction that matters for this account. The pass rule uses that after-tax wealth, not the pre-tax number alone.

The call test is not one of the ten. After the share results, the sleeve with the highest out-of-sample pre-tax compound return is replayed with calls. The option rules were fixed first. The choice of which sleeve gets them was not.

## The ten sleeves, 2016–2026

SPY, restarted at $5,000 on the same dates, compounded at 14.4% and fell 34%. That is the same SPY path as the ETF study.

| Sleeve | What it holds | CAGR | vs SPY | Worst decline | Months ahead | t | After-tax wealth |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Industry momentum | 3 stocks in each of the 2 leading sectors | 21.7% | +7.3 | −33% | 52% | 1.14 | $24,588 |
| 5-year losers, held a year | 5 worst 5-year returns | 13.7% | −0.7 | −67% | 50% | 0.16 | $14,928 |
| Sector just crossed its 200-day | up to 5 stocks in that sector | 13.2% | −1.2 | −32% | 43% | −0.18 | $13,355 |
| 3-year losers, quarterly | 5 worst 3-year returns | 8.3% | −6.1 | −70% | 44% | 0.09 | $9,158 |
| Breakout | near a high, heavy volume, sector up | 7.6% | −6.8 | −21% | 45% | −1.40 | $8,952 |
| Closest to the 52-week high | George and Hwang, top 5 | 6.9% | −7.5 | −29% | 45% | −1.62 | $8,118 |
| Earnings beat after a decline | drift only, announcement day skipped | 5.8% | −8.6 | −56% | 43% | −1.23 | $7,843 |
| Upgrade after a decline | analyst "up", stock down over 6 months | 4.5% | −9.9 | −59% | 47% | −0.63 | $7,110 |
| 52-week low back above the 50-day | still below the 200-day | −1.4% | −15.8 | −62% | 42% | −2.07 | $3,529 |
| Insider cluster after a 20% drop | two open-market buyers, SEC Form 4 | −3.5% | −17.9 | −69% | 43% | −1.74 | $3,368 |
| SPY | the sleeve's alternative | 14.4% |  | −34% |  |  | $18,372 |

Hit rate is the share of holding periods the sleeve beat SPY. For the monthly rules that is months. For the loser books it is quarters or years, which is why a 50% hit rate there is ten coin flips, not 130.

## Turnarounds

Long-term losers did not beat the index in a five-name book. The quarterly three-year loser list compounded at 8.3% and fell 70%. The annual five-year list, which is the De Bondt and Thaler horizon, compounded at 13.7% and fell 67%. Its average closed trade lagged SPY. The years that look like a reversal edge are lumpy: +82% in 2016, −44% in 2020, +164% in the partial year 2026. In-sample, that annual book did beat SPY (13.4% against 7.3%), which is the old result, in a window that includes the rebound from 2008. It did not survive the later window as a five-name sleeve. The 218 removed names with no price would have made a loser book worse, not better, if they could have been held.

A 52-week low that has climbed back through its 50-day average, while the 50-day is still under the 200-day, lost money out of sample (−1.4% a year) and was reliably behind SPY after 2019 (t = −2.7 on that slice). That is a falling knife with a moving-average costume.

Insider clusters are real filings, not a scraped headline. Form 4 open-market purchases from 2006 through the first quarter of 2026, two distinct owners within ten calendar days, and only after the stock was already down 20% over six months. The buy is the next open after the filing, not the transaction date. One hundred twenty-two trades out of sample. They beat SPY 35% of the time. The average trade lagged SPY by 3.4 percentage points (t = −3.5). The famous insider result is not this rule. This rule, which is the one that matches "buying after a decline," lost.

Earnings beats on beaten-down names were measured as the drift only. The announcement bar is observed and then skipped. The buy is the following open, held 60 trading days, and only if the prior six months were negative and the reported surprise was positive. Fifty-eight thousand earnings rows were available, mostly for names Yahoo still quotes, so this one is more survivor-biased than the loser books. Two hundred twenty-five out-of-sample trades beat SPY 38% of the time. The sleeve compounded at 5.8%. The in-sample sleeve did beat SPY (9.4% against 7.3%). The later window did not.

Analyst upgrades are the same shape. Action "up" in the free feed, stock down over six months, top five, held a month. The feed is long for the names that still trade (about 189,000 rows) and thin for names that do not. Five hundred fifty-three out-of-sample trades, ahead of SPY on 48% of them, sleeve compound return 4.5%.

## Breakouts

George and Hwang's nearness to the 52-week high, cut down to the five closest names in the S&P 500 and rebalanced every month, compounded at 6.9%. The academic result is a broad top third, held for months, long against a short book. Five names refreshed every month is a different bet, and it lagged. The average trade was slightly behind SPY.

The breakout rule (within 2% of the 252-day high, volume over 1.5 times the prior 50-day average, stock above its 50-day, sector ETF above its 200-day and up on the month) was in the market about three quarters of the time, with about three names when it was in. Compound return 7.6%. The average trade matched SPY. The milder 21% decline is the cash, not a better crash.

A sector ETF that has just crossed above its 200-day, with up to five stocks in it ranked by three-month return, compounded at 13.2% because the sleeve was invested only 40% of the time. The trades themselves were ahead of SPY by about 1.9 percentage points on average, and that trade-level t-statistic is 2.8 on 258 trades. Those trades overlap, and the pre-registered test was the sleeve, which trailed. A rule that is right on the entries and in cash the rest of the time does not beat an index he already holds. It is not adopted.

## Industry momentum, the one that led on dollars

Once a month, after the last close:

1. Rank XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, and XLY by total return over the past 126 trading days.
2. Keep the top two.
3. In each, among S&P 500 members with a price of at least $5 and $10 million of average daily dollar volume, keep the three stocks with the highest 126-day return.
4. Buy them in equal weight at the next session's open. Sell whatever is no longer on the list.

Six names when both sectors have three that qualify. Four hundred seventy round trips in the out-of-sample window. Fifty-three percent of trades were up. Forty-four percent of trades beat SPY over the same hold. The average trade beat SPY by 1.3 percentage points (t = 1.7 on the trades). The sleeve beat SPY in 67 of 130 months. The years it lagged were 2017, 2019, 2023, 2024, and 2025. The years it led include 2018 (+7% against −5%), 2020 (+37% against +18%), 2022 (+14% against −18%), and the partial year through November 2026. The worst month versus SPY was about −16 percentage points. The best was about +36.

After tax the gap shrinks, because almost every hold is short-term. $24,600 against $18,400 is a real difference in this path and a 34% larger ending account, not a double. In 2016–2019 the after-tax gap was $8,124 against $7,939. Nearly all of the after-tax lead is 2020 onward.

What would make this stop. A decade like 2004–2015, which this same rule already lost. A market where the leading sector's stocks mean-revert inside a month, which is what the 52-week-high book just did. A sector map that includes the companies later removed, which this test cannot see. More than one rule being tried at once: this was the best of ten, and the best of ten is allowed to look lucky. The t-statistic says the monthly excess is compatible with a true edge of zero.

If he runs it anyway, the check is one evening a month, six tickets the next morning, and the $5,000 is the whole sleeve. It will feel wrong in a year the index is narrow and the leaders are not in the two sectors the six-month return picked. 2019 and 2023 were those years. It does not replace the index hold, and it does not come with a smaller decline.

## Calls instead of shares

The industry-momentum entries were replayed with calls. Target 105 calendar days to expiration, strike set so the Black-Scholes delta is 0.70, volatility equal to the higher of the stock's 63-day realized vol and VIX, plus three volatility points. Exit when the share book would sell, or when 21 days of life remain, whichever is sooner. Five percent of the premium each side, plus $0.65 a contract. No dividend, no early exercise.

Of 786 name-slots, 430 were skipped because one contract cost more than that name's slice of $5,000. A 0.70-delta call on a expensive stock is a four-figure contract. The sleeve that actually traded was the cheaper names, not the book the shares held. Three hundred fifty-six calls were opened. Forty percent finished higher. The average call lost 1.5% of the premium paid. $5,000 became about $520, about −19% a year.

Two things are piled on top of each other. The contract size does not fit a $5,000 six-name sleeve, so the winners the share book actually owned were often unaffordable. And a one-month hold of a three-month call, after a 10-point round-trip haircut and an IV markup, does not keep the stock's monthly gain. A tighter spread than 5% would change the number. It would not make one contract of a $400 stock fit in an $800 slot. Shares are the expression that matched the signal. Calls, at this size, are a different and worse portfolio.

## What this does not claim

The 218 missing delistings are still missing. Industry momentum never had to hold them, which is the kinder test for a momentum rule and was not a choice made after seeing the 22%. The earnings and upgrade feeds are mostly surviving names. Insider filings stop at the first quarter of 2026 because the later quarterly files were not posted yet. None of those limits created a passing result. The sleeve that led on dollars failed the significance bar that was written down to stop exactly this kind of lead from being called an edge.

---

# What a $14,500 taxable account can actually run

Nothing in the pre-registered set beat buy-and-hold SPY on the rule written down before the run. From January 2016 through 30 November 2026, $14,500 in SPY became about $63,000 before tax and about $53,100 after a final long-term tax bill. The worst decline on that path was about 32%. The strategy with the biggest compound return, a weekly 200-day filter on TQQQ, made much more and fell 66%. Its monthly edge over SPY did not clear the multiple-testing bar, and a 66% decline is outside the risk this account was willing to take as a core holding.

The useful ranking is short. Holding the S&P 500 is the strategy the evidence supports. A weekly 200-day filter on that same index is the best crash-reducer that still made real money: about 11% a year before tax, a 16% decline, and it was in cash for the worst of March 2020 and the second half of 2022. After tax, most of that calmer path's advantage shrinks, because the filter sells winners. A 4% sleeve in TQQQ, on only while the Nasdaq-100 is above its own 200-day average, raised terminal wealth by a few thousand dollars and made the account's worst decline slightly worse. It did not clear the bar. Selling defined-risk put spreads at a 2% loss cap added about $21 a spread and lost to SPY after tax.

This is a sibling of the swing-scanner audit. That study's SPY path was about 9.2% a year in 2018–2022 and about 19.4% a year from 2023. This engine, on a different fill convention, gets 9.2% and 19.4% on those same windows. The Sunday stock screen is still not the thing to trade.

## The bar, written first

Rules, costs, windows, and the pass/fail test are in `research/preregister.py`. They were fixed before this run. The result file records a hash of that file. A variant was not added after the numbers came back.

A strategy is a confirmed edge only if all of the following hold on January 2016 through the last day of data, 30 November 2026:

- Monthly Sharpe, excess of T-bills, above SPY's.
- Worst decline at least 5 percentage points shallower than SPY's.
- Compound return no more than 3 percentage points below SPY's.
- Both 2016–2019 and 2020–2026 have a positive Sharpe, and neither drawdown is more than 10 points worse than SPY's in that slice.
- The t-statistic on monthly (strategy minus SPY) clears a two-sided 5% Bonferroni bar across the 15 tests. That critical value is 2.94. The mean excess has to be positive.
- Decisions are weekly or monthly, or a daily check after the close with a trade the next morning. A strategy that needs a screen during the day, or a trade every night, is measured and cannot be the recommendation.
- Worst decline no deeper than 40%. That is the core-holding cap.
- After the tax model below, terminal wealth is at least 90% of SPY's after-tax wealth, or the after-tax decline is at least 10 points shallower and the after-tax compound return is within 2 points of SPY's.

Each window starts in cash at $14,500. The in-sample window, 2003 through 2015, is description. It is not a second chance to pass. 2018–2022 and 2023–2026 are reported so they sit next to the swing audit. They are not a second test either.

Fills for indicator rules are the next session's open. The signal uses the close. Calendar rules (turn of the month, the overnight, the weekend) are known before the open they trade. Fidelity stock and ETF commissions are $0. Slippage is 1 bp a side on equity ETFs, 2 bp on GLD, DBC, and VNQ, and 5 bp on TQQQ. Bills are the 13-week yield, with no extra spread. The option approximation pays 15% of the modeled credit, at least $0.05 a share, plus $0.65 a leg to open.

Tax is a model, not a return. Short-term gains, T-bill interest, bond-fund distributions, REIT distributions, commodity-fund distributions, and covered-call ETF distributions are taxed at 29% (24% federal plus 5% state). Long-term gains and qualified equity dividends are taxed at 20% (15% plus 5%). A lot held more than 365 days is long-term. Losses offset gains and carry forward. Dividends are taxed in the year they are paid, including when they are reinvested. After-tax compound return uses wealth after selling everything at the end, so a buy-and-hold does not get to hide its tax forever. The drawdown and the Sharpe on the after-tax book use the mark-to-market path, including the tax paid at each year-end, and they leave the final sale out. That final bill is real, and it is not a crash he would have lived through in the middle of the decade. If his bracket is higher than 24%, every high-turnover rule looks worse than it does here. Holding SPY looks better.

Pre-tax SPY in the test window compounded at 14.42%. The dividend-adjusted close, over the same dates, compounded at 14.40%. That check is the engine agreeing with the total-return index. It is not a tuned tolerance.

## What was worth testing, and what has faded

The constraint that matters is the account, not the journal. Taxable, about $14,500, a day job, options approval for long options and defined-risk spreads, and the pattern-day-trader rule under $25,000. A rule has to be checkable after the close. These are the ideas that survive that filter, and what the later evidence did to them.

**Trend on a broad ETF.** Faber’s 10-month average, and the 200-day average that practitioners use for the same job, are old and simple. In the published samples they cut deep bear markets and sometimes raised the compound return. After the papers, the crash-cutting persisted (2008, and again 2022). The return advantage did not, because the years in between were a bull market and the filter’s errors are late re-entries. Dual momentum (Antonacci), which holds the stronger of US and international stocks only when that winner also beats T-bills, otherwise bonds, had its best advertisement in the decade that included 2008. Time-series momentum across stocks, bonds, and gold is the same idea spread over more than one market (Moskowitz, Ooi, Pedersen).

**Cross-sectional momentum.** Jegadeesh and Titman, 1993, is one of the few stock anomalies that kept replicating. It also crashes when last year’s losers snap back. A $14,500 account should not run a long/short stock book. The retail version is a monthly sort of sector ETFs. The individual-stock version was already the swing screen, and that screen lost to SPY on a universe biased in its favor.

**Short-term pullbacks.** Connors’ RSI(2): buy the index when the 2-day RSI closes under 5 and the index is above its 200-day average, sell when the RSI closes back above 65. Internal bar strength is the same idea with the position of the close inside the day’s range. Both were published around 2008–2009, so the whole modern sample is after publication. Short-term reversal in individual stocks faded once trading got cheap and fast. The index version is slower and still shows up in blogs. The question is whether the per-trade average is large enough, after tax, to beat just holding the index.

**Post-earnings drift.** Ball and Brown, Bernard and Thomas. For large stocks it is largely gone: prices take the surprise on the announcement, and the multi-week drift that a retail account could have bought has not been there in any reliable way since the mid-2000s (Martineau). What remains is mostly an overnight gap, which is the part a next-morning order pays rather than earns. Point-in-time surprise files are not in the free data. This study does not pretend to test it.

**Calendar.** The turn of the month (the last session and the first three of the new month) is the calendar effect that kept showing up after the January effect died. The overnight premium is real in the research: for long stretches, almost all of the index’s return accrued between the close and the next open. A Friday-close to Monday-open version is the only slice of that a person with a job could do without a daily order. Daily overnight trading is reported because the anomaly is famous. It is disqualified on lifestyle before the numbers, and the numbers do not rescue it.

**Sector rotation.** Top three of the nine original SPDR sectors by 12-month return, skipping the most recent month, and only if that return is positive. XLRE and XLC are left out because they listed later. Adding them would mean changing the menu after the fact.

**Volatility risk premium.** Implied volatility is usually higher than the volatility that follows. Cboe’s PUT index is a monthly at-the-money cash-secured SPX put, collateralized with T-bills. BXM is a covered call against the S&P 500. Both are published, rule-based, and not a fit to this file. They are also the wrong size: one SPX put is hundreds of thousands of dollars of notional, and one SPY cash-secured put is about 100 times a $700 share. The retail products are the funds. PUTW, the put-write ETF originally on this list, has no quote on the free feed. PBP, the Invesco S&P 500 BuyWrite fund listed since December 2007, takes that slot. It is a covered-call fund. XYLD is the other long covered-call fund. The account-sized test is separate and labeled as an approximation: once a month, if VIX is in contango and between 12 and 35, sell a put about 3% out of the money and buy one far enough below it that the most the spread can lose is 2% of the account. At $14,500 that width is $2. Both legs are priced with Black-Scholes at VIX as the volatility, no skew, held 21 trading days, cash settlement. Real puts are richer than that because of skew, so the credit here is probably too small. The losses use the real SPY path. A bad result from the approximation does not, by itself, kill the premium. PUT, BXM, PBP, and XYLD are the evidence.

**Leveraged ETFs with a trend filter.** TQQQ only while QQQ is above its 200-day average, checked once a week, otherwise T-bills. And the same idea as a 4% sleeve next to a 96% SPY core, which is the size at which a 50% drop in the sleeve costs about 2% of the account. This is not an academic anomaly. It is leverage plus a slow filter, and the live history of TQQQ starts in 2010, inside one long Nasdaq bull market.

Left out on purpose, before the run: individual-stock momentum and the swing score, 0DTE and the opening-range list, naked short options, anything that has to be watched intraday, sell-in-May, the January effect, a search over RSI cutoffs or moving-average lengths, and value or low-volatility stock sorts. Value had a lost decade and then a violent 2022. Low volatility got crowded. Neither is an aggressive-growth book for this account, and both need a stock universe this data set does not have without survivorship.

## How the test is built

Prices are split-adjusted daily bars from Yahoo, starting in 1999 where the fund exists. Signals use dividend-adjusted closes. Fills use the raw open, and the dividend is cash on the ex-date, reinvested into the fund that paid it. That is why the SPY path matches the adjusted close. A current S&P member list is not used. The funds are the ones in the rule, including the ones that spent years going sideways or down (DBC, VNQ, EFA, TQQQ itself in 2022).

The out-of-sample window is 4 January 2016 through 30 November 2026, 131 months. In-sample is 2 January 2003 through 31 December 2015, and it starts later for a fund that did not exist yet. TQQQ’s in-sample number is diluted by cash before February 2010. XYLD’s is diluted by cash before June 2013. Those two in-sample figures are not evidence of anything.

For every timing rule, the table also has a constant mix: the same average fraction in SPY, the rest in T-bills, rebalanced monthly. A calmer line that is just “held less stock” loses to that mix. Sharpe of a constant stock/bill mix stays near SPY’s Sharpe, because return and volatility scale together. A higher Sharpe than that mix is the timing claim. A higher compound return with a similar worst decline is the practical claim.

`python3 -m research.selftest` checks the fill timing, the tax rates, the dividend, the monthly signal, and the verdict rule without using this sample. `python3 -m research.run_research` rebuilds `research_output/edge_metrics.json`.

## Ranked results, 2016–2026

Pre-tax. Sharpe is monthly and excess of T-bills. “t vs SPY” is the t-statistic on the monthly difference. The bar is 2.94.

| Strategy | CAGR | Sharpe | Worst decline | In the market | t vs SPY | $14,500 became |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SPY, buy and hold | 14.4% | 0.84 | −32.0% | 100% |  | $62,974 |
| 50% SPY / 50% bills | 8.5% | 0.84 | −16.8% | 50% |  | $35,437 |
| 60% SPY / 40% IEF | 9.2% | 0.75 | −22.5% | 100% |  | $37,980 |
| 96% SPY, 4% timed TQQQ | 15.6% | 0.86 | −33.7% | 99% | +2.49 | $70,150 |
| 70% SPY, 30% GTAA | 12.0% | 0.85 | −24.5% | 90% | −2.37 | $50,083 |
| Put-spread overlay (model) | 14.7% | 0.85 | −32.1% | 99% | +0.41 | $64,575 |
| TQQQ, weekly 200-day | 35.6% | 0.84 | −65.5% | 81% | +2.43 | $401,564 |
| Weekly 200-day on SPY | 11.3% | 0.81 | −15.8% | 83% | −1.16 | $46,548 |
| Sector momentum, top 3 | 12.7% | 0.77 | −28.4% | 98% | −0.64 | $53,606 |
| Five-asset trend (GTAA) | 6.0% | 0.62 | −7.8% | 68% | −2.39 | $27,390 |
| Four-asset time-series momentum | 6.2% | 0.57 | −17.6% | 71% | −2.31 | $27,941 |
| XYLD, buy and hold | 7.8% | 0.53 | −34.0% | 100% | −2.80 | $33,032 |
| Dual momentum (GEM) | 8.5% | 0.51 | −32.1% | 100% | −2.16 | $35,381 |
| IBS pullback | 6.1% | 0.51 | −14.3% | 26% | −2.02 | $27,617 |
| Turn of the month | 5.6% | 0.50 | −11.3% | 19% | −2.16 | $26,173 |
| PBP, buy and hold | 6.8% | 0.48 | −30.6% | 100% | −2.97 | $29,808 |
| RSI(2) pullback | 4.1% | 0.35 | −11.2% | 7% | −2.40 | $22,466 |
| Friday close to Monday open | 1.8% | −0.04 | −23.1% | 21% | −2.95 | $17,515 |

Same window, after the tax model, wealth if he sold on the last day:

| Strategy | After-tax CAGR | After-tax worst decline | After-tax wealth | Tax paid along the way and at the end |
| --- | ---: | ---: | ---: | ---: |
| TQQQ, weekly 200-day | 30.0% | −65.5% | $252,789 | $70,781 |
| 96% SPY, 4% timed TQQQ | 13.2% | −33.7% | $56,121 | $10,940 |
| SPY, buy and hold | 12.6% | −32.4% | $53,112 | $9,695 |
| Put-spread overlay (model) | 12.4% | −32.1% | $51,902 | $9,776 |
| 70% SPY, 30% GTAA | 10.0% | −24.5% | $41,053 | $6,841 |
| Sector momentum | 9.9% | −28.4% | $40,483 | $8,362 |
| Weekly 200-day on SPY | 9.0% | −20.6% | $37,174 | $6,622 |
| 60/40 | 7.6% | −23.3% | $32,100 | $4,690 |
| 50% SPY / 50% bills | 6.9% | −16.8% | $30,117 | $4,257 |
| Dual momentum | 6.7% | −32.1% | $29,390 | $4,346 |
| XYLD | 5.4% | −35.8% | $25,803 | $6,383 |
| PBP | 5.1% | −32.4% | $24,973 | $4,352 |
| Five-asset trend | 4.7% | −10.9% | $23,835 | $2,783 |

None of the 15 cleared the bar. The closest positive t-statistics, +2.49 and +2.43 on the two TQQQ rules, are ordinary results once 15 rules are on trial. PBP, the weekend trade, and XYLD were significantly behind SPY, with t-statistics from −2.80 to −2.97.

## What each rule did

**Holding SPY.** This is the baseline and the winner on after-tax wealth among every rule whose worst decline stayed above −40%. The path was a good decade for US large caps, not a law. In-sample, 2003–2015, the same hold compounded at 8.7% and fell 55%. 2018 was −5%, 2022 was −19%, 2020 was +18% with the −32% decline inside the year. 2023 through late 2026 did the heavy lifting (about 19% a year from 2023, the same regime the swing audit measured). A planning number that treats 14% as normal is reading one window. The risk he is paid to hold is a decline of about a third, and sometimes half.

**Weekly 200-day average on SPY.** Fourteen round trips in eleven years, about eight months in each trade, half of them winners, profit factor about 8.9 because the winners were the long uptrends. Worst decline −15.8%, against −27% for a constant mix that was 83% SPY the whole time, and against −32% for full SPY. Compound return 11.3%, which is below that constant mix (12.5%) and below full SPY. Sharpe 0.81 against SPY’s 0.84. The filter earned its keep on the crash and gave it back on the re-entry. It was long on 19 February 2020, in cash on 23 March and 1 April, and long again on 1 June. 2020 still made 15%, against SPY’s 18%. It was long on 3 January 2022, in cash by 30 June, and still in cash on 3 January 2023. 2022 was −12% instead of −19%. 2019 was +13% against SPY’s +31%, and 2023 was +13% against +27%. Those two late entries are the whole cost. After tax the wealth is $37,174 against $53,112, and the worst decline on the after-tax path is −21% because the year-end tax checks land in the curve. Return per unit of worst decline still beats holding, and it beats “sell half and sit in bills” (that half-and-half book made 8.5% before tax and 6.9% after, with a −17% decline). It does not beat holding on the pre-registered Sharpe test, and the t-statistic versus SPY is −1.2.

**Five-asset trend.** SPY, EFA, IEF, DBC, VNQ, each 20% when that fund’s month-end price is above its own 10-month average, otherwise that slice in T-bills. Worst decline −7.8%. 2020 made +3%, 2022 made −5%. On 23 March 2020 the book was 20% intermediate Treasuries and the rest cash. In October 2022 it was all cash. That is the Faber property, and it showed up again out of sample. The compound return was 6.0%. A constant 68% in SPY, which is this book’s average exposure, made 10.6% with a −22% decline. An equal-weight hold of the same five funds, no timing, made 8.2% with a −26% decline. The timing cut the decline and it also cut the return, including against “just own the five and don’t trade.” Sharpe 0.62. Fine as a low-drama allocation. It is not an aggressive-growth book, and the t-statistic versus SPY is −2.4.

**70% SPY plus 30% of that five-asset trend.** Sharpe 0.85 against SPY’s 0.84, decline −24% against −32%, compound return 12.0%. A constant 90% SPY made 13.3% with a −29% decline, so the satellite bought about 5 points of crash reduction for about 1.3 points of return. After tax the wealth is $41,053. The t-statistic versus SPY is −2.4 because the return really is lower. This is a diluted index with a small diversifier, and the tax bill for moving the satellite around eats the smoothness.

**Dual momentum.** In-sample this is the strategy that looks like the book: 10.1% a year against SPY’s 8.7%, Sharpe 0.79 against 0.57, worst decline −21% against −55%. Out of sample it made 8.5%, Sharpe 0.51, and the worst decline was −32%, the same as SPY. The monthly check was still in SPY on 23 March 2020. It moved to bonds at the next month-end, after the crash, and was back in SPY by June, after a lot of the rebound. 2022 was the same shape: still long in January, in bonds by June, decline already taken. A monthly absolute-momentum switch does not protect a crash that happens inside the month. This is the cleanest “it worked in the sample that made it famous” result in the file.

**Sector momentum.** 12.7% a year, decline −28%, Sharpe 0.77. Eighty-eight holding spells, average gain about 3.6% a spell, t-statistic on those spells 2.8. That is a positive average trade. The book still trailed SPY, and it trailed an equal-weight hold of the same nine sectors (13.2% a year, Sharpe 0.80). The absolute filter did one visible thing: 2022 was +8% while SPY was −19%, which is energy, and energy was in the original nine. 2023 was +9% while SPY was +27%. Selection among sectors did not add a full-sample edge over owning them all, and owning them all did not add an edge over SPY.

**Four-asset time-series momentum** (SPY, EFA, IEF, GLD, each 25% when its own 12-month return is positive). 6.2% a year, decline −18%, behind a constant mix with the same average SPY exposure. Same conclusion as the five-asset trend, with a deeper hole.

**RSI(2) and IBS.** RSI(2) took 51 trades, won 73% of them, and the average trade was +0.43% (t = 1.67). IBS took 250 trades, won 63%, average trade +0.19% (t = 2.20). Both are the published shape: a high win rate and a small average. The account was in the market 7% of the time on RSI(2) and 26% on IBS, and the rest was bills, so the compound returns were 4.1% and 6.1%. A constant SPY weight equal to that time-in-market made less (3.2% and 5.5%) and had a much smaller worst decline (−2.4% and −8.7%), because a 7% SPY position cannot fall 11%. The pullback book is fully invested on the days it is in, so a bad dip is a real hole, and the Sharpe of both books (0.35 and 0.51) is well below the Sharpe of the tiny constant mix (0.84, the same as SPY, as scaling predicts). Every one of these trades is short-term. After tax, RSI(2) compounded at 2.9%. There is a small per-trade average. There is not a portfolio that beats holding the index, and the RSI average is compatible with noise at the usual t = 2 line. Using the signal as an add-on on top of a held index was not the pre-registered test, and it is not claimed here.

**Turn of the month.** In the market about 19% of sessions: the last open of the month through the fourth session’s open. Average trade +0.31%, 63% winners, t = 1.86 on 132 trades. Compound return 5.6%. In 2016–2019 that was +0.3% a year with a negative Sharpe. The later slice looked better because the bull market’s good days were not evenly spread, and a four-day window that catches a few of them will. A constant 19% SPY holding made 4.7% with a −7% decline, against this rule’s −11% decline. The calendar slice did not beat “own a little SPY all the time” on risk, and it did not beat owning SPY.

**The overnight and the weekend.** From the close to the next open, SPY compounded at about 10% a year before costs in this window. The cash session, open to close, compounded at about 4%. The old split is still there: more of the return is overnight than during the day. It is not “all of the return,” which is what the earlier papers found, and a round trip every night at 1 bp a side costs about 5 points a year. The tested overnight book, after that cost, compounded at 5.3% before tax and 3.9% after, with a −30% decline. The Friday-close to Monday-open slice compounded at 1.8% with a negative Sharpe and a t-statistic versus SPY of −2.95. The weekend is the part that failed, not a hidden version of the overnight premium. Both are short-term, every trade. Daily overnight also fails the day-job rule that was set before the run. Pattern-day-trader status does not by itself forbid a hold from the close to the next open. The return does.

**Covered calls and put writes.** Cboe PUT compounded at 8.1% with a −29% decline. Cboe BXM compounded at 7.3% with a −30% decline. SPY, close to close over the same days, compounded at 14.4% with a −34% decline. The premium was positive and the worst loss was a little shallower than the index. The bull market’s upside was larger than the premium. PBP compounded at 6.8% and XYLD at 7.8%, with declines as deep as SPY’s, and both t-statistics versus SPY were past −2.8. After tax they landed near 5% a year, because those funds distribute option income and this model taxes it as ordinary. That is the taxable-account version of “sell the upside.” In a decade when the upside was the whole point, they kept the decline and gave away the return.

**The $2-wide put spread.** Eighty-four spreads were opened. Sixteen months were skipped because VIX was not in contango or was outside 12–35. None were skipped for lack of credit or for the 2% cap; at this account size the width is $2 and one contract fits. Win rate 83%. Average profit about $21. Profit factor 1.28. The t-statistic on those spreads is 0.87. Across the whole window the overlay compounded 0.3 points above SPY before tax, the worst decline was the same −32%, and the t-statistic on the monthly difference was 0.41. After tax the overlay finished behind SPY ($51,902 against $53,112), because the spread’s gains are short-term and SPY’s gain is mostly deferred. The approximation is probably stingy on the credit, since it ignores put skew. A richer credit would have to be several times larger, and survive 2020 and 2022, before it would move a $14,500 account inside a 2% loss cap. One bad month that goes to the max loss costs about $200. Eighty-four months of $21 do not build a program. Cash-secured puts on SPY do not fit the account at all.

**TQQQ with the weekly filter.** Compound return 35.6%, Sharpe 0.84, the same Sharpe as SPY, worst decline −66%. The t-statistic versus SPY is +2.43, under 2.94. A constant 81% in TQQQ, no filter, compounded at 30.9% and fell 73%. The filter added some return and cut a little off an enormous decline. It did not turn leverage into a moderate investment. The in-sample figure (7% a year) is not a fair prior, because the fund did not exist for the first half of that window. The out-of-sample decade is the test, and it includes 2017 at +115%, 2022 at −35%, and a mark-to-market hole of 66% even with the filter. After tax, $14,500 became about $253,000, and the tax on the way was about $71,000. That wealth is the Nasdaq bull market with three-times daily reset, not a repeatable edge this study can certify. It fails the −40% core cap on its face.

**The 4% TQQQ sleeve.** This is the version that respects a small risk budget. Compound return 15.6% against SPY’s 14.4%, Sharpe 0.86 against 0.84, worst decline −33.7% against −32.0%. After tax, $56,121 against $53,112. The extra wealth is real in this path and about the size of a few good contributions. The decline is worse, not better. The t-statistic is +2.49. A weekly check can also be late: TQQQ can drop far more than 50% in the days between Friday closes, and a 50% drop was the assumption behind the 4% cap. The sleeve is the most aggressive thing in the file that does not take over the account. It is also a failed test under the rule that was set first.

## What to do on Sunday

**Hold the index.** Buy a broad S&P 500 ETF in the Fidelity account. SPY, VOO, and SPLG are the same exposure; SPLG’s share price fits a small account more easily, and fractional shares remove that issue either way. Reinvest the dividends. Put the monthly contribution into the same fund. Leave it there through a 30% decline. That last sentence is the strategy. Selling in the decline is how this baseline turns into the worst version of the timing rules, the one that realizes the loss and misses the re-entry.

There is no screen to watch. Pattern-day-trader status never comes up. The option approval can sit unused. The $1,000 of “active” cash can be in the same ETF, or in the settlement fund if that is what makes the contribution easy. It does not have a job as a trading float in this evidence.

What this window produced: about 14% a year before tax, a 32% decline, and about 13% a year if the whole gain is taxed at long-term rates at the end, with dividends taxed along the way. What the prior window produced, 2003–2015: about 9% a year and a 55% decline. Use both. A future decade can look like either, or like neither. The test says this beat the alternatives that were specified. It does not say the next ten years pay 14%.

**The weekly rule, if a 32% decline would cause a sale anyway.** Check once, after the last close of the week. That is Friday, or Thursday when Friday is a holiday. On any chart of SPY, read the close and the 200-day simple average.

- Close above the average, and the account is in bills: buy SPY at the next session’s open.
- Close below the average, and the account is in SPY: sell at the next session’s open, and leave the proceeds in T-bills (SGOV, BIL, or the settlement fund).
- Close on the same side as the current position: do nothing. Do not rebalance. Do not refresh the order.

In this test that fired 14 times in eleven years. Most Fridays the action is to close the chart. Costs were 1 bp a side and did not matter. The result to expect, if the next decade rhymes with 2016–2026, is something near 11% a year before tax, a decline nearer 16% than 32%, and a tax bill that pulls the after-tax result down toward 9% because the sales are often inside a year. 2019 and 2023 are the years this rule feels stupid. 2020 and 2022 are the years it feels obvious. Both are in the average.

**The 4% Nasdaq sleeve, only as a recorded speculation, not as a passed test.** Same weekly check, on QQQ rather than SPY. Ninety-six percent of the account stays in SPY and is not sold. Four percent is TQQQ while QQQ’s close is above QQQ’s 200-day average, and in T-bills otherwise. Put the weights back to 96/4 when the signal flips. In this sample that was worth about three thousand dollars of after-tax wealth and about two extra points of decline. Treat a loss of that entire 4% as possible between two weekly checks. Skip it if that would be annoying rather than acceptable. The test did not confirm it.

Skip the rest. Do not sell cash-secured puts against SPY. Do not buy the covered-call ETFs in this taxable account as a growth plan. Do not trade the RSI(2) or the turn-of-the-month as a replacement for holding. Do not trade the Friday-to-Monday gap. Do not take the Sunday swing email as a position. The earlier audit already measured that screen; this study did not reopen it.

## Time, cash, and the day job

Holding the index takes the time required to send the monthly contribution. The weekly 200-day check takes a few minutes after the close, and a ticket the next morning only when the line has been crossed. The TQQQ sleeve is that same check plus one extra ticker. None of these are day trades. None of them require the account during the workday.

The 1–2% risk limit fits a single option spread or a single stock with a stop. It does not fit “the whole account may only move 2%.” An index hold moves with the index. The tested ideas that stay inside a 2% loss per trade are the pullback books, sized as the whole account only while they are in a trade, and the $2 put spread. The pullbacks did not beat holding. The spread’s average profit was about twenty dollars.

## What would make the hold stop paying, and what would make the weekly rule worse

The hold stops paying in a long bear market, a lost decade, or a stretch where US large caps give back the premium the last ten years piled up. That is the risk in the 55% in-sample decline and the 32% out-of-sample decline. The operational failure is selling during it. A rule that is not written down before the decline gets rewritten at the bottom.

The weekly 200-day rule gets worse when the market falls hard and recovers before the average can catch up, which already happened on the way out of 2020 and on the way into 2023, and when it crosses the average several times in a sideways year. Each cross is a short-term tax event. A higher tax bracket than 24% raises that cost directly. The rule would also fail its own job if the account is checked monthly instead of weekly during a crash as fast as March 2020: the weekly version was already in cash by 23 March; a month-end version of dual momentum was not. Checking more often than weekly was not the test. The 200-day length was not searched. A different length that wins on this file would be a new experiment.

The TQQQ sleeve stops looking clever when the Nasdaq chops, when a crash happens between two Fridays, or when daily-reset leverage grinds in a flat market. The 2010–2026 life of that fund is one of the better trending stretches US growth stocks have had. The filter removed some of 2022 and it did not remove the possibility of a 66% hole in the part of the account that is actually in the fund.

The put-spread approximation would start to matter only if the credit were much larger than this model, the loss cap stayed at 2%, and the edge survived a down year after tax. The published PUT index, which is the generous institutional version of the same idea, did not beat SPY in this window. A fatter credit does not fix a decade in which the index itself was the better side of the trade.

Sector momentum and dual momentum would need the next decade to look like their in-sample decades, with long leadership trends and crashes slow enough for a monthly signal. This out-of-sample decade did not cooperate, and the instruction is not to wait for a variant that would have.

## What this does not settle

The tax model is a flat 24% federal plus 5% state, with qualified dividends and long-term gains at 15% plus 5%. It ignores the 3.8% net investment income tax, wash-sale adjustments, and the exact character of every ETF distribution. Covered-call distributions are taxed as ordinary here on purpose. A return of capital would make those funds look a bit better and would not close a 7-point gap to SPY.

The option spread is a model. There are no historical option quotes in the test. Skew is ignored, early assignment is ignored, and SPY options are American. The Cboe indexes are the real-world record of systematic index option selling, and they are the ones to believe. They lagged.

TQQQ does not have a 2008. A synthetic 3x path through that year was not built, because financing, the daily reset, and the fund’s expense are easy to get wrong in the direction that flatters the filter. The live fund’s own −66% decline is enough to keep it off the core.

The constant-mix comparisons use the strategy’s average exposure over the whole out-of-sample window, including the future of that window. They are a benchmark for reading the result. They are not a strategy, and they were not given a seat in the 15-test bar.

Fifteen rules are a lot, and they are correlated. Bonferroni is a hard bar on purpose. Dropping it would let the 4% TQQQ sleeve through on a t-statistic of 2.5, with a worse decline than SPY and one bull market underneath. That is not the standard this file set.

A later decade can pay a trend follower, a put seller, or a sector rotator better than it pays the index. The honest use of this study is to require that decade to show up in the data before it is traded, and to keep the account in the index while it doesn’t.
