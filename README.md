# bvmt-stock-market-analysis
This notebook examines the Tunisian stock market (BVMT) using the CSV and JSON files in the same directory. It covers market performance, individual stocks, relationships, seasonality, and exploratory forecasting.

It is based on financial concepts, statistical methods, probability theory, and machine learning models.

Before exploring the notebook, I recommend taking some time to understand a few financial and machine learning principles. This will help you understand the reasoning behind the code in each cell. Don't worry, in the sections below, you will find explanations of the questions, the principles behind them, and the code used to answer them.

## Data Collection and Preparation

The data used in this project was collected from different online sources and prepared for analysis.

Several tools and libraries were used during the data collection process, including:

- **Selenium:** for browser automation and extracting data from dynamic web pages.
- **BeautifulSoup:** for parsing HTML content and extracting relevant information from web pages.
- **yfinance:** for retrieving historical financial data from Yahoo Finance.

The collected data was then cleaned, structured, and stored in CSV and JSON files for further analysis.

# 1. Descriptive Analysis — Market Overview

This section explores the Tunisian stock market from a macro perspective, focusing on its overall performance, sector composition, and trading activity.

The objective is to establish a general understanding of the BVMT before moving on to the analysis of individual stocks.

The analysis addresses four main dimensions:

1. **Market Performance:** Evaluate the evolution of the TUNINDEX over the past five years.
2. **Sector Composition:** Examine the distribution of listed companies across sectors.
3. **Trading Activity:** Analyze the distribution and concentration of trading activity across companies.
4. **Market Direction:** Compare the number of positive, negative, and unchanged trading days across years.

This section is organized around eight questions, each exploring one of the dimensions mentioned above.

### 1. How has the TUNINDEX performed over the past five years?

This question is straightforward. We simply need to understand how the index has evolved over the selected period.

Here is the formula used to calculate its total performance:

$$
\text{Performance} =
\left(\frac{P_{\text{final}}}{P_{\text{initial}}}-1\right)\times100
$$

### 2. Which sectors account for the largest number of listed companies?

This question explores which sectors have the largest number of companies listed on the BVMT. However, having the largest number of companies does not automatically mean that a sector generates the highest income or returns, or represents the largest share of the market's value.

### 3. How are trading volumes distributed across the market?

First, it is important to understand that trading activity can be measured in different ways. Trading volume can refer to the number of shares exchanged, while traded value represents the monetary value of those exchanges.

A share is a unit of ownership in a company. When investors buy and sell shares, transactions take place on the stock market.

In this question, we want to understand how trading activity is distributed among the companies listed on the BVMT over the selected five-year period.

To do so, we use the `volume_mdt` column and calculate its average for each company. This allows us to examine the distribution of the average annual traded value across companies.

### 4. How many positive vs. negative trading days are there each year?

By positive and negative trading days, we mean trading sessions during which the daily return of the TUNINDEX is either positive or negative.

The daily return represents the percentage change in the index's closing price between two consecutive trading sessions. We calculate it using the following formula:

$$
R_t = \frac{P_t-P_{t-1}}{P_{t-1}}\times100
$$

A positive return means that the index's closing price increased compared to the previous trading session, while a negative return means that it decreased. If the return is equal to zero, the session is considered unchanged.

We ask this question to explore how many upward, downward, and unchanged trading sessions the TUNINDEX experienced in each year over the selected period. This helps us understand the general direction of the market during each year.

However, the number of positive or negative sessions alone does not tell us how large the price movements were.

### 5. Which stocks exhibit the highest volatility?

In this question, we want to identify which companies have experienced the greatest variability in their annual price changes.

Volatility is a measure of how much returns fluctuate over time. To measure it, we use the standard deviation of `variation_pourcent` for each company.

A higher standard deviation indicates that the company's annual returns are more dispersed around their average, while a lower standard deviation indicates that they are more consistent.

It is important to understand that a company with the highest volatility is not necessarily performing better than other companies. High volatility can result from significant positive or negative changes, so it does not automatically mean higher returns.

### 6. Which stocks have delivered the highest returns over 1-year and 3-year periods?

In this question, we use the `cloture` (closing price) column, which represents the stock's price at the end of a trading session.

We want to identify the companies that achieved the highest returns over two different periods: one year and three years.

For the one-year period, we compare the closing prices in 2025 and 2026 using the following formula:

$$
R_{1\text{ year}} =
\frac{P_{2026}-P_{2025}}{P_{2025}}\times100
$$

For the three-year period, we compare the closing prices in 2023 and 2026. However, instead of calculating only the total return, we calculate the Compound Annual Growth Rate (CAGR), which represents the average annual compounded growth rate over the three years:

$$
CAGR =
\left[
\left(\frac{P_{2026}}{P_{2023}}\right)^{\frac{1}{3}}-1
\right]\times100
$$

This allows us to rank companies according to their price performance over these periods.

Note that these calculations are based only on stock prices and do not include dividends.

### 7. How are stock prices distributed across listed companies?

In this question, we examine how closing prices are distributed across the companies listed on the BVMT.

We use the `cloture` column for 2026 and sort the companies in ascending order of their closing prices. This allows us to compare the observed share prices across companies.

However, a higher share price does not necessarily mean that a company is larger or more valuable than another one. Share prices alone are not sufficient to compare company size or market valuation.

### 8. Are there stocks that exhibit little or no price movement due to illiquidity?

Illiquidity occurs when a stock is not traded frequently or when buying and selling it is difficult.

In this question, we want to identify companies that may exhibit low trading activity and limited price variability.

To investigate this, we use two indicators:

- **Standard deviation of annual returns (`variation_pourcent`):** measures how much a company's annual returns vary over the observed period.
- **Mean annual traded value (`volume_mdt`):** measures the average monetary value traded for a company.

Combining these indicators can help us identify stocks that may have low trading activity and limited price variability.

However, these indicators do not prove that a stock is illiquid. Since the available stock data is annual, we cannot identify daily periods with no trading or no price movement.

It is also important to remember that high liquidity does not necessarily mean better performance or higher returns.

# 2. Relationship and Seasonality Analysis

In this section, we explore the relationships between different market indicators, as well as how market activity varies across different periods.

The analysis investigates relationships such as:

- The relationship between stocks belonging to the same sector.
- The relationship between trading volume and price changes.
- The relationship between TUNINDEX returns and EUR/TND exchange-rate changes.

It also examines how market activity varies across different periods, such as:

- Religious holidays.
- Different seasons of the year.
- Days of the week.

This section is organized around seven questions, each exploring a specific relationship or seasonal pattern.

### 1. Do stocks in the same sector move together?

In this question, we investigate whether companies belonging to the same sector tend to experience similar annual price changes.

First, we plot the average annual price variation of companies within each sector to observe how their performance evolves over time.

Then, we calculate the Pearson correlation between the annual price variations (`variation_pourcent`) of companies within the same sector.

The correlation coefficient helps us understand the relationship between two companies:

- A value close to **+1** indicates a strong positive relationship: their annual variations tend to move in the same direction.
- A value close to **-1** indicates a strong negative relationship: their annual variations tend to move in opposite directions.
- A value close to **0** indicates little or no linear relationship.

We then calculate the average pairwise correlation for each sector to get an overall idea of how companies within that sector move together.

However, correlation does not imply causation. A relationship between two companies' price variations does not mean that one company's movements cause the other's.

### 2. Is trading volume related to price changes?

In this question, we want to investigate whether trading activity is related to stock price changes.

To do so, we calculate the Pearson correlation between the annual traded value (`volume_mdt`) and the annual price variation (`variation_pourcent`).

The correlation coefficient helps us determine whether higher traded values tend to be associated with positive or negative annual price changes, or whether there is little linear relationship between these two variables.

We also use a scatter plot to visualize the relationship between traded value and annual price variation.

However, correlation does not imply causation. Even if we observe a relationship between trading activity and price changes, we cannot conclude that one directly causes the other.

### 3. How do TUNINDEX returns relate to EUR/TND exchange-rate changes?

In this question, we investigate whether daily TUNINDEX returns are related to daily EUR/TND exchange-rate changes.

To do so, we match the observations from both datasets using their dates and calculate the Pearson correlation coefficient between their daily percentage changes.

This helps us determine whether the two variables tend to move in the same direction, in opposite directions, or whether there is little linear relationship between them.

Based on our results, we do not observe a clear linear relationship between TUNINDEX returns and EUR/TND exchange-rate changes over the studied period.

However, this does not necessarily mean that no relationship exists, since Pearson correlation measures only linear relationships.

### 4. Do bank stocks respond to BCT policy decisions?

In this question, we explore the relationship between the annual performance of companies in the banking sector and the average TMM (Money Market Rate) for each year.

The monthly TMM values were collected manually from ilBoursa.com and stored in a Python dictionary. No web scraping was performed.

We then calculate:

- The average annual price variation of companies belonging to the banking sector.
- The average TMM for each year, using the available monthly values.

Finally, we plot both indicators on the same graph using two different vertical axes to compare how they evolve over time.

This provides a descriptive comparison of bank stock performance and the TMM. However, it does not establish a causal relationship or prove that BCT policy decisions directly affect bank stock prices.

### 5. Are there seasonal patterns in the BVMT?

In this question, we investigate whether TUNINDEX daily returns exhibit different patterns during religious periods and across calendar quarters.

First, we focus on two important religious periods in Tunisia: Ramadan and Eid al-Fitr. Since their dates change every year in the Gregorian calendar, we use the `hijri_converter` Python library to convert Gregorian dates into Hijri dates.

We then build a function to identify whether each trading session belongs to Ramadan, Eid al-Fitr, or another period. This function is applied to the daily TUNINDEX dataset.

We also divide the year into four calendar quarters to investigate possible differences in market behavior across the year.

For each period, we calculate three descriptive statistics:

- **Mean:** the average daily return during the period.
- **Standard deviation:** measures the variability of daily returns.
- **Count:** the number of observations in the period.

The observation count is important when interpreting the results. A comparison between periods with very different numbers of observations may be misleading, especially when one period contains very few observations.

These comparisons are descriptive and do not establish that religious periods or calendar quarters cause changes in market performance.

### 6. Is market activity different by weekday?

In this question, we investigate whether trading activity varies across the days of the week.

First, we extract the weekday from each date in the daily TUNINDEX dataset. Then, we group the observations by weekday and calculate the average reported trading volume for each day.

Finally, we use a bar plot to compare the average trading volume across weekdays and identify possible differences in market activity.

### 7. Is TUNINDEX performance different around scheduled reporting dates?

In this question, we investigate whether TUNINDEX performance differs around scheduled financial reporting dates.

The reporting dates were collected manually from ilBoursa.com and stored in the notebook. This analysis follows an exploratory event-study approach. The methodological choices made here are specific to this project and should not be considered a standardized event-study methodology.

The analysis follows several steps:

**1. Calculate actual returns**

First, we calculate the daily TUNINDEX returns using the percentage change in its closing price.

**2. Define the event window**

For each scheduled reporting date, we identify the first trading session occurring on or after that date. This session is considered Day 0.

We then select an event window containing five trading sessions before and five trading sessions after Day 0, giving us a total of eleven observations.

**3. Define the estimation window**

We use the thirty trading sessions preceding the event window to calculate the average daily return. This average is used as the expected return for our analysis.

**4. Calculate abnormal returns**

The abnormal return represents the difference between the actual daily return and the expected return:

$$
AR_t=R_t-R_{\text{expected}}
$$

**5. Calculate cumulative abnormal returns**

We combine the abnormal returns from the different event dates by calculating their average for each relative trading day. Then, we calculate the cumulative sum of these average abnormal returns to obtain the average cumulative abnormal return (CAR).

This allows us to visualize how abnormal returns accumulate around the scheduled reporting dates.

**6. Statistical test**

Finally, we apply a one-sample t-test to determine whether the mean of the pooled abnormal returns is statistically different from zero.

The null hypothesis is that the mean abnormal return is equal to zero, while the alternative hypothesis is that it is different from zero.

The p-value is used to evaluate the statistical evidence against the null hypothesis.

This analysis is exploratory. Its results should be interpreted cautiously, since the selected dates, event window, and estimation period are project-specific choices. Moreover, a statistical association does not establish that the reporting dates caused the observed market movements.

# 3. Predictive Questions

In this section, we explore whether machine learning models and statistical methods can help predict or analyze different aspects of the Tunisian stock market.

The analysis focuses on several topics, including:

- Predicting the next-day direction of the TUNINDEX using technical indicators.
- Modeling and forecasting market volatility.
- Identifying potential signals before significant market rises.
- Evaluating portfolio strategies and their risk-return trade-offs.
- Comparing different investment approaches and market performances.
- Investigating the relationship between liquidity and stock returns.
- Comparing the BVMT with international stock market indices.
- Exploring whether news sentiment can provide useful information for predicting the next-day market direction.

The section is organized around eight main questions.

### 1. Can technical indicators predict the next-day direction?

In this question, we investigate whether technical indicators can help predict the next trading session's direction.

We use three indicators as input features:

- **RSI (Relative Strength Index):** measures the strength and speed of recent price movements.
- **MACD (Moving Average Convergence Divergence):** helps analyze market momentum and potential trend changes.
- **Trading Volume:** represents the reported trading volume for the current session.

We calculate the RSI and MACD using the `ta` Python library.

Next, we create a `Prix_Demain` column using the `shift(-1)` function to retrieve the closing price of the next trading session.

We then create a binary target variable:

- **1:** if the next session's closing price is higher than the current session's closing price.
- **0:** otherwise, meaning that the price either decreases or remains unchanged.

After separating the input features (`X`) from the target (`y`), we train a Random Forest Classifier to predict the next-session direction.

Finally, we evaluate the model using a chronological train-test split, a classification report, and a confusion matrix.

Note that the model predicts the direction of the next session, not its exact closing price.

### 2. Can high-volatility periods be forecast?

In this question, we investigate whether market volatility can be modeled and forecast over time.

First, we calculate the daily TUNINDEX returns using the percentage change in its closing price.

Then, we apply a GARCH(1,1) model (Generalized Autoregressive Conditional Heteroskedasticity) to estimate the conditional volatility of daily returns.

GARCH models are particularly useful in financial markets because volatility is not constant over time. Periods of high volatility can be followed by other periods of high volatility, a phenomenon known as volatility clustering.

After fitting the model, we visualize the estimated conditional volatility over time and generate a one-step-ahead forecast to estimate the expected volatility for the next trading session.

This approach allows us to model the evolution of volatility and forecast its next-session level. However, it does not explicitly classify periods as high- or low-volatility periods.

### 3. Is there an early signal before large rises?

In this question, we investigate whether certain indicators may provide early signals before significant increases in the TUNINDEX.

First, we convert the daily TUNINDEX data into weekly observations using resampling:

- **Closing Price:** we keep the last closing price of each week.
- **Trading Volume:** we calculate the total trading volume for each week.

Next, we calculate several indicators:

- **Weekly Return:** the percentage change in the weekly closing price.
- **RSI (Relative Strength Index):** calculated using weekly closing prices.
- **4-Week Average Volume:** the rolling average of trading volume over four weeks.
- **Volume Ratio:** the ratio between the current week's trading volume and its four-week average.

The Volume Ratio is calculated using the following formula:

$$
\text{Volume Ratio}_t =
\frac{\text{Weekly Volume}_t}
{\text{4-Week Average Volume}_t}
$$

We then create a target variable to identify whether a major rise is expected during the following week:

- **Surge Coming:** if the next week's return is greater than 5%.
- **Normal State:** otherwise.

Finally, we compare the average RSI and Volume Ratio values between the two groups and use boxplots to visualize their distributions.

The objective is to investigate whether momentum and trading activity show potential warning signals before significant market rises.

This is an exploratory analysis: it helps identify possible patterns but does not establish that these indicators can reliably predict future rises.

### 4. Can a five-stock portfolio improve the return-to-risk ratio?

In this question, we investigate whether combining five stocks into a diversified portfolio can improve the return-to-risk ratio.

**Portfolio Simulation**

We reshape the annual stock return data into a matrix, with years as rows and company tickers as columns. We then calculate:

- The average annual return of each stock.
- The covariance matrix, which measures how stock returns vary together.

Next, we perform 15,000 portfolio simulations. In each simulation:

1. We randomly select five companies from the candidate pool.
2. We assign a random weight to each selected company.
3. We normalize the weights so that their sum equals 100%.
4. We calculate the portfolio's expected return and volatility.

Finally, we calculate the Sharpe Ratio for each portfolio to evaluate its risk-adjusted return.

The portfolio with the highest Sharpe Ratio is selected as the optimal portfolio among the simulated combinations.

The results are visualized using a scatter plot showing the relationship between portfolio risk and expected return, with the Sharpe Ratio represented by the color scale.

Note that this is an exploratory simulation based on historical annual returns, rather than a guarantee of future portfolio performance.

### 5. Which performs better: buy and hold or a simple timing rule?

In this question, we compare two investment strategies applied to the daily TUNINDEX history: a passive Buy and Hold strategy and an active Market Timing strategy.

We start with an initial capital of 10,000 TND and calculate how its value evolves under each strategy.

**1. Buy and Hold Strategy**

This is a passive investment strategy. We invest the initial capital at the beginning of the period and remain invested throughout the entire study period.

The portfolio value is updated using the daily TUNINDEX returns:

$$
Capital_t=Capital_{t-1}\times(1+R_t)
$$

**2. Market Timing Strategy**

This is an active strategy based on two Simple Moving Averages (SMA):

- SMA 20: the average closing price over the previous 20 trading sessions.
- SMA 50: the average closing price over the previous 50 trading sessions.

We generate the following trading signal:

- **1:** when SMA 20 is above SMA 50, indicating a market position.
- **0:** otherwise, indicating that we stay out of the market.

To avoid using information from the current session to calculate its own return, we shift the signal by one trading session.

We also include estimated brokerage fees of 0.2% for each executed transaction.

The strategy's daily return is calculated by combining the market return with the position held, after deducting transaction costs.

Finally, we compare the final portfolio values and total returns of both strategies to determine which performed better over the selected period.

This is a historical backtest. Its results do not guarantee that the same strategy will perform similarly in the future.

### 6. Do more liquid stocks outperform less liquid stocks?

In this question, we investigate whether more liquid stocks tend to achieve better returns than less liquid stocks.

First, we calculate the average annual traded value (`volume_mdt`) for each company. We then calculate the median of these company-level averages and use it as a threshold to classify stocks into two groups:

- **More-Liquid Stocks:** companies with an average traded value equal to or above the median.
- **Less-Liquid Stocks:** companies with an average traded value below the median.

Next, we group the observations according to their liquidity category and calculate several descriptive statistics:

- Number of observations.
- Average annual return.
- Median annual return.
- Standard deviation of annual returns, used as a measure of return variability and risk.

Finally, we apply Welch's t-test to compare the average annual returns of the two groups.

The null hypothesis states that the two groups have equal mean returns, while the alternative hypothesis states that their mean returns are different.

The p-value helps us determine whether the observed difference in average returns is statistically significant.

This analysis helps us investigate whether liquidity is associated with stock performance. However, it does not establish that higher liquidity causes better returns.

### 7. How does the BVMT compare with the CAC 40 and S&P 500?

In this question, we compare the performance of the Tunisian stock market, represented by the TUNINDEX, with two major international indices:

- **CAC 40:** represents the French stock market.
- **S&P 500:** represents the US stock market.

First, we download the daily historical data of the CAC 40 and S&P 500 from Yahoo Finance using the `yfinance` Python library. We use the same study period as the available daily TUNINDEX history.

Next, we align the three datasets using their dates and combine them into a single DataFrame.

Since the indices have different initial values and are expressed in different local currencies, we normalize their values using a Base 100 approach:

$$
Index_{\text{Base 100},t} =
\frac{Index_t}{Index_0}\times100
$$

This allows us to compare their relative performance over the same period, independently of their initial index levels.

We then calculate several performance and risk indicators:

- **Daily Returns:** percentage changes between consecutive closing values.
- **Total Return:** the overall percentage change between the first and last observations.
- **Annualized Return:** the average daily return multiplied by 252 trading sessions.
- **Annualized Volatility:** the standard deviation of daily returns multiplied by the square root of 252.

Finally, we calculate the correlation matrix between the daily returns of the three indices to examine how their market movements are related.

Note that Base 100 normalization does not convert returns into a common currency. The comparison therefore reflects index performance in their respective local markets, rather than the return obtained by an investor after currency conversion.

### 8. Can financial news sentiment predict the next-day TUNINDEX direction?

In this question, we investigate whether the sentiment expressed in financial news articles can provide useful information for predicting the next trading session's TUNINDEX direction.

First, we process the collected financial news articles using TextBlob with the `PatternAnalyzer` sentiment analyzer.

For each publication date, we calculate:

- **Average Sentiment:** the average sentiment score of the articles published on that date.
- **Number of Articles:** the total number of articles associated with that date.

We then define a binary target based on the next trading session's TUNINDEX return:

- **1:** if the next session's return is positive.
- **0:** otherwise.

To investigate the predictive value of news sentiment, we build two Random Forest classification models.

**1. Sentiment-Only Model**

The first model uses only two input features: the average news sentiment and the number of articles. It is trained on dates for which news data is available.

**2. Hybrid Model**

The second model combines news sentiment with technical indicators. Its input features are:

- RSI (Relative Strength Index).
- MACD (Moving Average Convergence Divergence).
- Average news sentiment.
- Number of articles.

This allows us to investigate whether combining news-based information with technical indicators can improve next-day direction predictions.

Finally, we evaluate the models using classification reports and confusion matrices, and examine the feature importance of the hybrid model.

An important limitation is that the news dataset contains publication dates but not exact publication times. Therefore, we cannot always establish whether an article was available before the corresponding market session ended. This creates a potential look-ahead bias that must be considered when interpreting the results.
