# Comprehensive Flight Data Analysis Summary

## Analysis Overview
This analysis addresses 9 key questions about flight patterns, delays, and airline performance using flight data from January 2024.

---

## Question 1: Which airline has the greatest number of cancelled flights?

**Answer:** Cancellation data is not available in this dataset. The dataset contains flight delay information but not cancellation records.

**Potential Causes for Flight Cancellations:**
- Weather conditions (storms, fog, snow, hurricanes)
- Mechanical issues with aircraft
- Crew availability problems
- Air traffic control restrictions
- Airport operational issues
- Security concerns
- Labor strikes
- Economic factors (low demand, fuel costs)

**Note:** To answer this question accurately, a dataset with cancellation fields (CANCELLED, CANCELLATION_CODE) would be required.

---

## Question 2: Which year had the most cancelled flights?

**Answer:** Cancellation data is not available in this dataset. The available data covers only 2024.

**Potential Causes for Flight Cancellations by Year:**
- Economic recessions (reduced demand)
- Major weather events (hurricanes, blizzards)
- Global events (pandemics, wars, terrorist attacks)
- Industry strikes
- Fuel price spikes
- Regulatory changes

**Is it wise to make decisions only based on data?**
- Data provides insights but context is crucial
- External factors (pandemics, disasters) can skew results
- Multiple data sources and expert judgment are recommended
- Consider qualitative factors alongside quantitative data

---

## Question 3: Which domestic airline routes had the largest flight traffic?

**Answer:** Based on the analysis of 582,425 flights in January 2024:

**Top Busiest Routes:**
1. Chicago, IL → Dallas/Fort Worth, TX
2. Dallas/Fort Worth, TX → Chicago, IL
3. Atlanta, GA → Dallas/Fort Worth, TX
4. Denver, CO → Chicago, IL
5. Chicago, IL → Atlanta, GA

**Key Findings:**
- Major hub cities (Chicago, Dallas, Atlanta, Denver) dominate the busiest routes
- Round-trip routes between major hubs show high traffic
- These routes are critical for the airline network connectivity

**Visualization:** See `q3_busiest_routes.png`

---

## Question 4 & 5: World's Biggest Airlines and Main Rivals (1987-2008)

**Answer:** This dataset only contains data from 2024. Historical data from 1987-2008 is not available.

**Historical Context (Based on Industry Records):**
- **American Airlines** was typically among the largest
- **Delta Air Lines** was a major competitor
- **United Airlines** was also in the top tier
- **Southwest Airlines** grew significantly during this period

**Main Rivals in the US Airline Industry:**
- American Airlines vs. United Airlines
- Delta Air Lines vs. American Airlines
- Southwest Airlines (low-cost carrier) vs. legacy carriers

**Current Market Share (Based on 2024 Data):**
- American Airlines Inc.: Largest market share
- Southwest Airlines Co.: Second largest
- United Air Lines Inc.: Third largest
- Delta Air Lines Inc.: Fourth largest

**Visualization:** See `q4_5_airline_market_share.png`

---

## Question 6: Which year sees the most flight bookings?

**Answer:** The dataset contains only 2024 data, so 2024 has the most flights with 582,425 flights recorded.

**Note:** For a comprehensive analysis across multiple years, data from previous years would be required.

**Visualization:** See `q6_year_bookings.png`

---

## Question 7: Which month of the year do people travel most frequently?

**Answer:** The dataset contains only January 2024 data, so January shows 582,425 flights.

**Typical Travel Patterns (General Knowledge):**
- **Peak Months:** June, July, August (summer vacation)
- **Holiday Months:** December (Christmas/New Year), November (Thanksgiving)
- **Low Months:** January, February (post-holiday period)

**Note:** To answer this question accurately, data from all 12 months would be required.

**Visualization:** See `q7_month_travel.png`

---

## Question 8: Which day of the month saw the highest number of passengers?

**Answer:** Based on January 2024 data:

**Top 10 Days of Month with Most Flights:**
1. Day 2: 20,169 flights
2. Day 7: 20,021 flights
3. Day 26: 19,923 flights
4. Day 19: 19,912 flights
5. Day 25: 19,891 flights
6. Day 18: 19,872 flights
7. Day 28: 19,822 flights
8. Day 12: 19,812 flights
9. Day 15: 19,804 flights
10. Day 21: 19,750 flights

**Key Findings:**
- Early month (Day 2, Day 7) shows high travel, likely business travel
- Mid-to-late month (Days 18-28) also shows high activity
- Day 2 had the highest number of flights

**Visualization:** See `q8_day_of_month.png`

---

## Question 9: Which day of the week saw the highest number of passengers?

**Answer:** Based on January 2024 data:

**Flights by Day of Week:**
1. **Monday:** 97,081 flights (Highest)
2. **Wednesday:** 91,274 flights
3. **Tuesday:** 90,477 flights
4. **Friday:** 78,898 flights
5. **Thursday:** 78,674 flights
6. **Sunday:** 78,241 flights
7. **Saturday:** 67,780 flights (Lowest)

**Key Findings:**
- **Monday** has the highest number of flights, likely due to business travel
- **Weekdays** (Monday-Friday) show consistently higher flight counts than weekends
- **Saturday** has the lowest number of flights
- Business travel patterns dominate the flight schedule

**Visualization:** See `q9_day_of_week.png`

---

## Additional Analysis Insights

### 1. Average Delay by Airline
**Top Airlines by Average Delay:**
1. American Airlines Inc.: 34.80 minutes
2. Frontier Airlines Inc.: 32.85 minutes
3. JetBlue Airways: 32.08 minutes
4. Allegiant Air: 25.31 minutes
5. United Air Lines Inc.: 25.19 minutes

**Best Performing Airlines (Lowest Delays):**
1. Southwest Airlines Co.: 17.98 minutes
2. Hawaiian Airlines Inc.: 20.32 minutes
3. Alaska Airlines Inc.: 20.69 minutes

**Visualization:** See `additional_delay_by_carrier.png`

### 2. Peak Departure Times
**Top 5 Peak Departure Hours:**
1. 06:00: 41,731 flights
2. 07:00: 39,655 flights
3. 08:00: 38,799 flights
4. 10:00: 37,269 flights
5. 18:00: 36,997 flights

**Key Findings:**
- Early morning (6-8 AM) shows highest departure activity
- Evening (6 PM) also shows high activity
- These times align with business travel patterns

**Visualization:** See `additional_departure_times.png`

### 3. Delay Types Analysis
**Average Delays by Type:**
- **Late Aircraft Delay:** 7.07 minutes (Highest)
- **Carrier Delay:** 5.69 minutes
- **NAS Delay (National Air System):** 3.12 minutes
- **Weather Delay:** 1.85 minutes
- **Security Delay:** 0.04 minutes (Lowest)

**Key Findings:**
- Late aircraft delays are the primary cause of delays
- Carrier-related delays are the second major factor
- Weather delays are relatively low in this dataset
- Security delays are negligible

**Visualization:** See `additional_delay_types.png`

### 4. Distance vs Delay
**Correlation:** -0.011 (Very weak negative correlation)

**Key Findings:**
- No significant relationship between flight distance and delay
- Delays are not dependent on flight distance
- Other factors (weather, carrier, airport congestion) are more influential

**Visualization:** See `additional_distance_vs_delay.png`

### 5. Route Delay Analysis
**Routes with Highest Average Delays:**
1. Philadelphia, PA → Trenton, NJ: 1,157 minutes
2. Charlotte Amalie, VI → Dallas/Fort Worth, TX: 780 minutes
3. Reno, NV → New York, NY: 638 minutes

**Note:** These routes may have fewer flights, causing higher variance in delay calculations.

---

## Summary Dashboard

A comprehensive summary dashboard has been created showing:
- Top airlines by flight count
- Flights by month
- Flights by day of week
- Delay distribution
- Top busiest routes
- Distance distribution
- Average delay by airline
- On-time vs delayed flights
- Flights by departure hour

**Visualization:** See `summary_dashboard.png`

---

## Key Conclusions

1. **Business Travel Dominates:** Monday shows the highest flight activity, indicating business travel is the primary driver.

2. **Hub Cities are Critical:** Major hub cities (Chicago, Dallas, Atlanta, Denver) handle the most traffic.

3. **Delay Patterns Vary by Carrier:** Significant differences in delay performance between airlines, with Southwest showing the best on-time performance.

4. **Late Aircraft Delays are Primary Issue:** Late aircraft delays are the main cause of flight delays, suggesting operational efficiency improvements are needed.

5. **Peak Travel Times:** Early morning (6-8 AM) and evening (6 PM) show the highest departure activity.

6. **Data Limitations:** The dataset covers only January 2024, limiting temporal analysis. For comprehensive insights, multi-year and multi-month data would be beneficial.

---

## Recommendations

1. **For Airlines:**
   - Focus on improving operational efficiency to reduce late aircraft delays
   - Optimize scheduling during peak travel times (Monday, early morning)
   - Learn from best-performing airlines (Southwest, Hawaiian, Alaska)

2. **For Travelers:**
   - Consider traveling on weekends for potentially lower delays
   - Avoid peak departure times if flexibility exists
   - Choose airlines with better on-time performance records

3. **For Future Analysis:**
   - Collect multi-year data for trend analysis
   - Include cancellation data for comprehensive analysis
   - Add passenger count data for more accurate traffic analysis
   - Include weather data for better delay cause analysis

---

## Generated Visualizations

All visualizations have been saved as PNG files:
- `q1_cancellations.png` - Cancellation analysis (data not available)
- `q2_year_cancellations.png` - Year-wise cancellations (data not available)
- `q3_busiest_routes.png` - Top busiest routes
- `q4_5_airline_market_share.png` - Airline market share
- `q6_year_bookings.png` - Flight bookings by year
- `q7_month_travel.png` - Travel by month
- `q8_day_of_month.png` - Travel by day of month
- `q9_day_of_week.png` - Travel by day of week
- `additional_delay_by_carrier.png` - Delay analysis by airline
- `additional_distance_vs_delay.png` - Distance vs delay correlation
- `additional_departure_times.png` - Peak departure times
- `additional_delay_types.png` - Delay types analysis
- `summary_dashboard.png` - Comprehensive summary dashboard

---

## Data Source

- **Dataset:** T_ONTIME_MARKETING.csv
- **Time Period:** January 2024
- **Total Flights Analyzed:** 582,425
- **Airlines:** 10 major US airlines
- **Routes:** Domestic US routes

---

*Analysis completed on: November 2024*
*Analysis Script: comprehensive_flight_analysis.py*
