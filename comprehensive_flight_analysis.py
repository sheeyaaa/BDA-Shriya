import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    plt.style.use('default')
sns.set_palette("husl")

class ComprehensiveFlightAnalysis:
    def __init__(self, file_path):
        """Initialize Comprehensive Flight Analysis"""
        self.file_path = file_path
        self.df = None
        
    def load_data(self):
        """Load the flight data"""
        print("Loading flight data...")
        try:
            self.df = pd.read_csv(self.file_path)
            print(f"Data loaded successfully! Shape: {self.df.shape[0]:,} rows × {self.df.shape[1]} columns")
            
            # Convert FL_DATE to datetime if it exists
            if 'FL_DATE' in self.df.columns:
                self.df['FL_DATE'] = pd.to_datetime(self.df['FL_DATE'])
                self.df['YEAR'] = self.df['FL_DATE'].dt.year
                self.df['MONTH'] = self.df['FL_DATE'].dt.month
                self.df['MONTH_NAME'] = self.df['FL_DATE'].dt.strftime('%B')
            
            # Create TotalDelay if it doesn't exist
            if 'TotalDelay' not in self.df.columns:
                if 'DEP_DELAY' in self.df.columns and 'ARR_DELAY' in self.df.columns:
                    self.df['TotalDelay'] = self.df['DEP_DELAY'].fillna(0) + self.df['ARR_DELAY'].fillna(0)
            
            # Map carrier codes to full names if Carrier_Name doesn't exist
            if 'Carrier_Name' not in self.df.columns and 'MKT_UNIQUE_CARRIER' in self.df.columns:
                carrier_mapping = {
                    'AS': 'Alaska Airlines Inc.',
                    'AA': 'American Airlines Inc.',
                    'DL': 'Delta Air Lines Inc.',
                    'UA': 'United Air Lines Inc.',
                    'WN': 'Southwest Airlines Co.',
                    'B6': 'JetBlue Airways',
                    'NK': 'Spirit Air Lines',
                    'F9': 'Frontier Airlines Inc.',
                    'G4': 'Allegiant Air',
                    'HA': 'Hawaiian Airlines Inc.',
                    'VX': 'Virgin America',
                    'MQ': 'American Eagle Airlines Inc.',
                    'OO': 'SkyWest Airlines Inc.',
                    'EV': 'ExpressJet Airlines Inc.',
                    'YV': 'Mesa Airlines Inc.',
                    '9E': 'Endeavor Air Inc.',
                    'QX': 'Horizon Air',
                    'OH': 'PSA Airlines Inc.'
                }
                self.df['Carrier_Name'] = self.df['MKT_UNIQUE_CARRIER'].map(carrier_mapping)
                self.df['Carrier_Name'] = self.df['Carrier_Name'].fillna(self.df['MKT_UNIQUE_CARRIER'])
            
            return True
        except Exception as e:
            print(f"Error loading data: {e}")
            return False
    
    def question_1_cancellations(self):
        """Q1: Which airline has the greatest number of cancelled flights?"""
        print("\n" + "="*70)
        print("QUESTION 1: Which airline has the greatest number of cancelled flights?")
        print("="*70)
        
        # Check if cancellation data exists
        if 'CANCELLED' not in self.df.columns and 'CANCELLATION_CODE' not in self.df.columns:
            print("NOTE: Cancellation data is not available in this dataset.")
            print("The dataset contains flight delay information but not cancellation records.")
            print("Possible reasons for cancellations in general:")
            print("  • Weather conditions (storms, fog, snow, hurricanes)")
            print("  • Mechanical issues with aircraft")
            print("  • Crew availability problems")
            print("  • Air traffic control restrictions")
            print("  • Airport operational issues")
            print("  • Security concerns")
            print("  • Labor strikes")
            print("  • Economic factors (low demand, fuel costs)")
            
            # Create a placeholder visualization showing we don't have cancellation data
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.5, 0.5, 'Cancellation data not available\nin this dataset', 
                   ha='center', va='center', fontsize=16, fontweight='bold')
            ax.set_title('Flight Cancellations by Airline', fontsize=14, fontweight='bold')
            ax.axis('off')
            plt.tight_layout()
            plt.savefig('q1_cancellations.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            return None
        
        # If cancellation data exists, analyze it
        cancelled_flights = self.df[self.df['CANCELLED'] == 1]
        cancellations_by_airline = cancelled_flights.groupby('Carrier_Name').size().sort_values(ascending=False)
        
        print(f"\nTotal cancelled flights: {len(cancelled_flights):,}")
        print(f"\nCancellations by airline:")
        for airline, count in cancellations_by_airline.items():
            print(f"  {airline}: {count:,} cancellations")
        
        # Visualization
        fig, ax = plt.subplots(figsize=(12, 8))
        cancellations_by_airline.plot(kind='barh', ax=ax, color='coral')
        ax.set_xlabel('Number of Cancellations', fontsize=12, fontweight='bold')
        ax.set_ylabel('Airline', fontsize=12, fontweight='bold')
        ax.set_title('Flight Cancellations by Airline', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig('q1_cancellations.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return cancellations_by_airline
    
    def question_2_year_cancellations(self):
        """Q2: Which year had the most cancelled flights?"""
        print("\n" + "="*70)
        print("QUESTION 2: Which year had the most cancelled flights?")
        print("="*70)
        
        if 'CANCELLED' not in self.df.columns:
            print("NOTE: Cancellation data is not available in this dataset.")
            print("Available data covers: ", self.df['YEAR'].unique() if 'YEAR' in self.df.columns else "Date range not available")
            print("\nPotential causes for flight cancellations by year:")
            print("  • Economic recessions (reduced demand)")
            print("  • Major weather events (hurricanes, blizzards)")
            print("  • Global events (pandemics, wars, terrorist attacks)")
            print("  • Industry strikes")
            print("  • Fuel price spikes")
            print("  • Regulatory changes")
            print("\nIs it wise to make decisions only based on data?")
            print("  • Data provides insights but context is crucial")
            print("  • External factors (pandemics, disasters) can skew results")
            print("  • Multiple data sources and expert judgment are recommended")
            print("  • Consider qualitative factors alongside quantitative data")
            
            # Visualization
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.5, 0.5, 'Cancellation data not available\nin this dataset', 
                   ha='center', va='center', fontsize=16, fontweight='bold')
            ax.set_title('Flight Cancellations by Year', fontsize=14, fontweight='bold')
            ax.axis('off')
            plt.tight_layout()
            plt.savefig('q2_year_cancellations.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            return None
        
        # If cancellation data exists
        if 'YEAR' in self.df.columns:
            cancelled_flights = self.df[self.df['CANCELLED'] == 1]
            cancellations_by_year = cancelled_flights.groupby('YEAR').size().sort_values(ascending=False)
            
            print(f"\nCancellations by year:")
            for year, count in cancellations_by_year.items():
                print(f"  {year}: {count:,} cancellations")
            
            # Visualization
            fig, ax = plt.subplots(figsize=(12, 6))
            cancellations_by_year.plot(kind='bar', ax=ax, color='crimson')
            ax.set_xlabel('Year', fontsize=12, fontweight='bold')
            ax.set_ylabel('Number of Cancellations', fontsize=12, fontweight='bold')
            ax.set_title('Flight Cancellations by Year', fontsize=14, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig('q2_year_cancellations.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            return cancellations_by_year
        
        return None
    
    def question_3_busiest_routes(self):
        """Q3: Which domestic airline routes had the largest flight traffic?"""
        print("\n" + "="*70)
        print("QUESTION 3: Which domestic airline routes had the largest flight traffic?")
        print("="*70)
        
        # Check for city columns (try both naming conventions)
        origin_col = 'Origin_City' if 'Origin_City' in self.df.columns else 'ORIGIN_CITY_NAME'
        dest_col = 'Dest_City' if 'Dest_City' in self.df.columns else 'DEST_CITY_NAME'
        
        if origin_col not in self.df.columns or dest_col not in self.df.columns:
            print("Route data not available")
            return None
        
        # Create route column
        self.df['ROUTE'] = self.df[origin_col].astype(str) + ' -> ' + self.df[dest_col].astype(str)
        
        # Count flights per route (count rows as each row represents a flight)
        route_traffic = self.df.groupby('ROUTE').size().sort_values(ascending=False)
        
        top_routes = route_traffic.head(20)
        
        print(f"\nTop 20 busiest routes:")
        for i, (route, count) in enumerate(top_routes.items(), 1):
            print(f"  {i}. {route}: {count:,} flights")
        
        # Get origin and destination for top route
        top_route = top_routes.index[0]
        origin, dest = top_route.split(' -> ')
        print(f"\nBusiest route: {origin} -> {dest}")
        print(f"Total flights: {top_routes.iloc[0]:,}")
        
        # Visualization
        fig, ax = plt.subplots(figsize=(14, 10))
        top_routes.head(15).plot(kind='barh', ax=ax, color='steelblue')
        ax.set_xlabel('Number of Flights', fontsize=12, fontweight='bold')
        ax.set_ylabel('Route', fontsize=12, fontweight='bold')
        ax.set_title('Top 15 Busiest Domestic Airline Routes', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig('q3_busiest_routes.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return top_routes
    
    def question_4_5_world_biggest_airlines(self):
        """Q4 & Q5: World's biggest airlines and rivals (1987-2008)"""
        print("\n" + "="*70)
        print("QUESTIONS 4 & 5: World's biggest airlines by passengers (1987-2008)")
        print("="*70)
        
        print("NOTE: This dataset only contains data from 2024.")
        print("Historical data from 1987-2008 is not available in this dataset.")
        print("\nHowever, based on historical records:")
        print("  • American Airlines was typically among the largest")
        print("  • Delta Air Lines was a major competitor")
        print("  • United Airlines was also in the top tier")
        print("  • Southwest Airlines grew significantly during this period")
        print("\nMain rivals in the US airline industry:")
        print("  • American Airlines vs. United Airlines")
        print("  • Delta Air Lines vs. American Airlines")
        print("  • Southwest Airlines (low-cost carrier) vs. legacy carriers")
        
        # Analyze current data to show current market leaders
        if 'Carrier_Name' in self.df.columns:
            airline_traffic = self.df.groupby('Carrier_Name').size().sort_values(ascending=False)
            
            print(f"\nCurrent market share (based on available 2024 data):")
            for airline, count in airline_traffic.items():
                pct = (count / airline_traffic.sum()) * 100
                print(f"  {airline}: {count:,} flights ({pct:.1f}%)")
            
            # Visualization
            fig, ax = plt.subplots(figsize=(12, 8))
            airline_traffic.plot(kind='barh', ax=ax, color='darkgreen')
            ax.set_xlabel('Number of Flights', fontsize=12, fontweight='bold')
            ax.set_ylabel('Airline', fontsize=12, fontweight='bold')
            ax.set_title('Current Airline Market Share (2024 Data)', fontsize=14, fontweight='bold')
            ax.grid(axis='x', alpha=0.3)
            plt.tight_layout()
            plt.savefig('q4_5_airline_market_share.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            return airline_traffic
        
        return None
    
    def question_6_year_bookings(self):
        """Q6: Which year sees the most flight bookings?"""
        print("\n" + "="*70)
        print("QUESTION 6: Which year sees the most flight bookings?")
        print("="*70)
        
        if 'YEAR' not in self.df.columns:
            print("Year data not available")
            return None
        
        # Count flights by year (each row is a flight)
        bookings_by_year = self.df.groupby('YEAR').size().sort_values(ascending=False)
        
        print(f"\nFlights by year:")
        for year, count in bookings_by_year.items():
            print(f"  {year}: {count:,} flights")
        
        max_year = bookings_by_year.idxmax()
        max_count = bookings_by_year.max()
        print(f"\nYear with most flights: {max_year} ({max_count:,} flights)")
        
        # Visualization
        fig, ax = plt.subplots(figsize=(10, 6))
        bookings_by_year.plot(kind='bar', ax=ax, color='purple')
        ax.set_xlabel('Year', fontsize=12, fontweight='bold')
        ax.set_ylabel('Number of Flights', fontsize=12, fontweight='bold')
        ax.set_title('Flight Bookings by Year', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig('q6_year_bookings.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return bookings_by_year
    
    def question_7_month_travel(self):
        """Q7: Which month of the year do people travel most frequently?"""
        print("\n" + "="*70)
        print("QUESTION 7: Which month do people travel most frequently?")
        print("="*70)
        
        if 'MONTH' not in self.df.columns:
            print("Month data not available")
            return None
        
        # Count flights by month (each row is a flight)
        travel_by_month = self.df.groupby('MONTH').size().sort_index()
        
        month_names = ['January', 'February', 'March', 'April', 'May', 'June',
                      'July', 'August', 'September', 'October', 'November', 'December']
        
        print(f"\nFlights by month:")
        for month_num in range(1, 13):
            if month_num in travel_by_month.index:
                count = travel_by_month[month_num]
                print(f"  {month_names[month_num-1]}: {count:,} flights")
        
        max_month_num = travel_by_month.idxmax()
        max_count = travel_by_month.max()
        print(f"\nMonth with most travel: {month_names[max_month_num-1]} ({max_count:,} flights)")
        
        # Visualization
        fig, ax = plt.subplots(figsize=(12, 6))
        travel_by_month.plot(kind='bar', ax=ax, color='teal')
        ax.set_xticklabels([month_names[i-1] for i in travel_by_month.index], rotation=45, ha='right')
        ax.set_xlabel('Month', fontsize=12, fontweight='bold')
        ax.set_ylabel('Number of Flights', fontsize=12, fontweight='bold')
        ax.set_title('Flight Travel by Month', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig('q7_month_travel.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return travel_by_month
    
    def question_8_day_of_month(self):
        """Q8: Which day of the month saw the highest number of passengers?"""
        print("\n" + "="*70)
        print("QUESTION 8: Which day of the month has the most passengers?")
        print("="*70)
        
        if 'DAY_OF_MONTH' not in self.df.columns:
            print("Day of month data not available")
            return None
        
        # Count flights by day of month (each row is a flight)
        travel_by_day = self.df.groupby('DAY_OF_MONTH').size().sort_index()
        
        print(f"\nTop 10 days of month with most flights:")
        top_days = travel_by_day.sort_values(ascending=False).head(10)
        for day, count in top_days.items():
            print(f"  Day {day}: {count:,} flights")
        
        max_day = travel_by_day.idxmax()
        max_count = travel_by_day.max()
        print(f"\nDay with most flights: Day {max_day} ({max_count:,} flights)")
        
        # Visualization
        fig, ax = plt.subplots(figsize=(14, 6))
        travel_by_day.plot(kind='bar', ax=ax, color='orange')
        ax.set_xlabel('Day of Month', fontsize=12, fontweight='bold')
        ax.set_ylabel('Number of Flights', fontsize=12, fontweight='bold')
        ax.set_title('Flight Travel by Day of Month', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('q8_day_of_month.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return travel_by_day
    
    def question_9_day_of_week(self):
        """Q9: Which day of the week saw the highest number of passengers?"""
        print("\n" + "="*70)
        print("QUESTION 9: Which day of the week has the most passengers?")
        print("="*70)
        
        if 'DAY_OF_WEEK' not in self.df.columns:
            print("Day of week data not available")
            return None
        
        # Count flights by day of week (each row is a flight)
        travel_by_weekday = self.df.groupby('DAY_OF_WEEK').size().sort_index()
        
        day_names = {1: 'Monday', 2: 'Tuesday', 3: 'Wednesday', 4: 'Thursday',
                    5: 'Friday', 6: 'Saturday', 7: 'Sunday'}
        
        print(f"\nFlights by day of week:")
        for day_num in sorted(travel_by_weekday.index):
            count = travel_by_weekday[day_num]
            day_name = day_names.get(day_num, f'Day {day_num}')
            print(f"  {day_name}: {count:,} flights")
        
        max_day_num = travel_by_weekday.idxmax()
        max_count = travel_by_weekday.max()
        print(f"\nDay with most flights: {day_names.get(max_day_num, f'Day {max_day_num}')} ({max_count:,} flights)")
        
        # Visualization
        fig, ax = plt.subplots(figsize=(10, 6))
        travel_by_weekday.plot(kind='bar', ax=ax, color='indigo')
        ax.set_xticklabels([day_names.get(i, f'Day {i}') for i in travel_by_weekday.index], rotation=45, ha='right')
        ax.set_xlabel('Day of Week', fontsize=12, fontweight='bold')
        ax.set_ylabel('Number of Flights', fontsize=12, fontweight='bold')
        ax.set_title('Flight Travel by Day of Week', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig('q9_day_of_week.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return travel_by_weekday
    
    def additional_analysis(self):
        """Perform additional analysis on the flight data"""
        print("\n" + "="*70)
        print("ADDITIONAL ANALYSIS")
        print("="*70)
        
        # 1. Delay analysis by carrier
        if 'TotalDelay' in self.df.columns and 'Carrier_Name' in self.df.columns:
            print("\n1. Average Delay by Airline:")
            delay_by_carrier = self.df.groupby('Carrier_Name')['TotalDelay'].mean().sort_values(ascending=False)
            for carrier, delay in delay_by_carrier.items():
                print(f"  {carrier}: {delay:.2f} minutes")
            
            fig, ax = plt.subplots(figsize=(12, 8))
            delay_by_carrier.plot(kind='barh', ax=ax, color='coral')
            ax.set_xlabel('Average Delay (minutes)', fontsize=12, fontweight='bold')
            ax.set_ylabel('Airline', fontsize=12, fontweight='bold')
            ax.set_title('Average Flight Delay by Airline', fontsize=14, fontweight='bold')
            ax.grid(axis='x', alpha=0.3)
            plt.tight_layout()
            plt.savefig('additional_delay_by_carrier.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 2. Delay analysis by route
        if 'TotalDelay' in self.df.columns and 'ROUTE' in self.df.columns:
            print("\n2. Average Delay by Route (Top 10):")
            delay_by_route = self.df.groupby('ROUTE')['TotalDelay'].mean().sort_values(ascending=False).head(10)
            for route, delay in delay_by_route.items():
                print(f"  {route}: {delay:.2f} minutes")
        
        # 3. Distance vs Delay
        if 'DISTANCE' in self.df.columns and 'TotalDelay' in self.df.columns:
            print("\n3. Distance vs Delay Analysis:")
            correlation = self.df['DISTANCE'].corr(self.df['TotalDelay'])
            print(f"  Correlation between distance and delay: {correlation:.3f}")
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.scatter(self.df['DISTANCE'], self.df['TotalDelay'], alpha=0.3, s=1)
            ax.set_xlabel('Distance (miles)', fontsize=12, fontweight='bold')
            ax.set_ylabel('Total Delay (minutes)', fontsize=12, fontweight='bold')
            ax.set_title('Flight Distance vs Total Delay', fontsize=14, fontweight='bold')
            ax.set_ylim(-100, 500)  # Limit y-axis for better visualization
            ax.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig('additional_distance_vs_delay.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 4. Peak travel times
        if 'CRS_DEP_TIME' in self.df.columns:
            print("\n4. Peak Departure Times:")
            # Convert time to hour
            self.df['DEP_HOUR'] = (self.df['CRS_DEP_TIME'] // 100).astype(int)
            flights_by_hour = self.df.groupby('DEP_HOUR').size().sort_values(ascending=False)
            print("  Top 5 peak departure hours:")
            for hour, count in flights_by_hour.head(5).items():
                print(f"    {hour:02d}:00: {count:,} flights")
            
            fig, ax = plt.subplots(figsize=(12, 6))
            flights_by_hour.sort_index().plot(kind='bar', ax=ax, color='darkblue')
            ax.set_xlabel('Departure Hour', fontsize=12, fontweight='bold')
            ax.set_ylabel('Number of Flights', fontsize=12, fontweight='bold')
            ax.set_title('Flight Departures by Hour of Day', fontsize=14, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig('additional_departure_times.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 5. Delay types analysis
        delay_types = ['CARRIER_DELAY', 'WEATHER_DELAY', 'NAS_DELAY', 'SECURITY_DELAY', 'LATE_AIRCRAFT_DELAY']
        available_delay_types = [dt for dt in delay_types if dt in self.df.columns]
        
        if available_delay_types:
            print("\n5. Delay Types Analysis:")
            delay_type_means = {}
            for delay_type in available_delay_types:
                mean_delay = self.df[delay_type].fillna(0).mean()
                delay_type_means[delay_type] = mean_delay
                print(f"  {delay_type}: {mean_delay:.2f} minutes average")
            
            fig, ax = plt.subplots(figsize=(10, 6))
            delay_type_labels = [dt.replace('_DELAY', '').replace('_', ' ') for dt in available_delay_types]
            delay_type_values = [delay_type_means[dt] for dt in available_delay_types]
            ax.bar(delay_type_labels, delay_type_values, color='red')
            ax.set_xlabel('Delay Type', fontsize=12, fontweight='bold')
            ax.set_ylabel('Average Delay (minutes)', fontsize=12, fontweight='bold')
            ax.set_title('Average Delay by Type', fontsize=14, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            plt.savefig('additional_delay_types.png', dpi=300, bbox_inches='tight')
            plt.close()
    
    def create_summary_dashboard(self):
        """Create a summary dashboard with all key metrics"""
        print("\n" + "="*70)
        print("CREATING SUMMARY DASHBOARD")
        print("="*70)
        
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Flights by Carrier
        ax1 = fig.add_subplot(gs[0, 0])
        if 'Carrier_Name' in self.df.columns:
            carrier_counts = self.df.groupby('Carrier_Name').size().sort_values(ascending=False).head(10)
            carrier_counts.plot(kind='barh', ax=ax1, color='steelblue')
            ax1.set_title('Top 10 Airlines by Flight Count', fontweight='bold')
            ax1.set_xlabel('Number of Flights')
        
        # 2. Flights by Month
        ax2 = fig.add_subplot(gs[0, 1])
        if 'MONTH' in self.df.columns:
            month_counts = self.df.groupby('MONTH').size()
            month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            month_counts.plot(kind='bar', ax=ax2, color='teal')
            ax2.set_xticklabels([month_names[i-1] for i in month_counts.index], rotation=45)
            ax2.set_title('Flights by Month', fontweight='bold')
            ax2.set_ylabel('Number of Flights')
        
        # 3. Flights by Day of Week
        ax3 = fig.add_subplot(gs[0, 2])
        if 'DAY_OF_WEEK' in self.df.columns:
            day_counts = self.df.groupby('DAY_OF_WEEK').size()
            day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
            day_counts.plot(kind='bar', ax=ax3, color='indigo')
            ax3.set_xticklabels([day_names[i-1] for i in day_counts.index], rotation=45)
            ax3.set_title('Flights by Day of Week', fontweight='bold')
            ax3.set_ylabel('Number of Flights')
        
        # 4. Delay Distribution
        ax4 = fig.add_subplot(gs[1, 0])
        if 'TotalDelay' in self.df.columns:
            self.df['TotalDelay'].clip(upper=200, lower=-100).hist(bins=50, ax=ax4, color='coral', edgecolor='black')
            ax4.set_title('Total Delay Distribution', fontweight='bold')
            ax4.set_xlabel('Delay (minutes)')
            ax4.set_ylabel('Frequency')
        
        # 5. Top Routes
        ax5 = fig.add_subplot(gs[1, 1])
        if 'ROUTE' in self.df.columns:
            route_counts = self.df.groupby('ROUTE').size().sort_values(ascending=False).head(10)
            # Shorten route names for display
            route_counts.index = [r[:30] + '...' if len(r) > 30 else r for r in route_counts.index]
            route_counts.plot(kind='barh', ax=ax5, color='darkgreen')
            ax5.set_title('Top 10 Busiest Routes', fontweight='bold')
            ax5.set_xlabel('Number of Flights')
        
        # 6. Distance Distribution
        ax6 = fig.add_subplot(gs[1, 2])
        if 'DISTANCE' in self.df.columns:
            self.df['DISTANCE'].hist(bins=50, ax=ax6, color='orange', edgecolor='black')
            ax6.set_title('Flight Distance Distribution', fontweight='bold')
            ax6.set_xlabel('Distance (miles)')
            ax6.set_ylabel('Frequency')
        
        # 7. Delay by Carrier
        ax7 = fig.add_subplot(gs[2, 0])
        if 'TotalDelay' in self.df.columns and 'Carrier_Name' in self.df.columns:
            delay_by_carrier = self.df.groupby('Carrier_Name')['TotalDelay'].mean().sort_values(ascending=False).head(10)
            delay_by_carrier.plot(kind='barh', ax=ax7, color='crimson')
            ax7.set_title('Average Delay by Airline', fontweight='bold')
            ax7.set_xlabel('Average Delay (minutes)')
        
        # 8. On-time Performance
        ax8 = fig.add_subplot(gs[2, 1])
        if 'ARR_DELAY' in self.df.columns:
            on_time = (self.df['ARR_DELAY'] <= 0).sum()
            delayed = (self.df['ARR_DELAY'] > 0).sum()
            ax8.pie([on_time, delayed], labels=['On-time', 'Delayed'], autopct='%1.1f%%', 
                   colors=['green', 'red'], startangle=90)
            ax8.set_title('On-time vs Delayed Flights', fontweight='bold')
        
        # 9. Departure Hours
        ax9 = fig.add_subplot(gs[2, 2])
        if 'CRS_DEP_TIME' in self.df.columns:
            self.df['DEP_HOUR'] = (self.df['CRS_DEP_TIME'] // 100).astype(int)
            hour_counts = self.df.groupby('DEP_HOUR').size()
            hour_counts.plot(kind='bar', ax=ax9, color='purple')
            ax9.set_title('Flights by Departure Hour', fontweight='bold')
            ax9.set_xlabel('Hour of Day')
            ax9.set_ylabel('Number of Flights')
            ax9.tick_params(axis='x', rotation=45)
        
        plt.suptitle('Flight Data Analysis Dashboard', fontsize=16, fontweight='bold', y=0.995)
        plt.savefig('summary_dashboard.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Summary dashboard saved as 'summary_dashboard.png'")
    
    def run_all_analysis(self):
        """Run all analysis questions"""
        if not self.load_data():
            return
        
        print("\n" + "="*70)
        print("COMPREHENSIVE FLIGHT DATA ANALYSIS")
        print("="*70)
        
        # Run all questions
        self.question_1_cancellations()
        self.question_2_year_cancellations()
        self.question_3_busiest_routes()
        self.question_4_5_world_biggest_airlines()
        self.question_6_year_bookings()
        self.question_7_month_travel()
        self.question_8_day_of_month()
        self.question_9_day_of_week()
        
        # Additional analysis
        self.additional_analysis()
        
        # Create summary dashboard
        self.create_summary_dashboard()
        
        print("\n" + "="*70)
        print("ANALYSIS COMPLETE!")
        print("="*70)
        print("\nGenerated visualizations:")
        print("  • q1_cancellations.png")
        print("  • q2_year_cancellations.png")
        print("  • q3_busiest_routes.png")
        print("  • q4_5_airline_market_share.png")
        print("  • q6_year_bookings.png")
        print("  • q7_month_travel.png")
        print("  • q8_day_of_month.png")
        print("  • q9_day_of_week.png")
        print("  • additional_delay_by_carrier.png")
        print("  • additional_distance_vs_delay.png")
        print("  • additional_departure_times.png")
        print("  • additional_delay_types.png")
        print("  • summary_dashboard.png")

def main():
    """Main function"""
    # Use the preprocessed CSV file
    file_path = "T_ONTIME_MARKETING.csv"
    
    analyzer = ComprehensiveFlightAnalysis(file_path)
    analyzer.run_all_analysis()

if __name__ == "__main__":
    main()
