import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('default')
sns.set_palette("husl")

class FlightDataProcessor:
    def __init__(self, file_path, sample_size=None):
        self.file_path = file_path
        self.sample_size = sample_size
        self.df = None
        self.processed_df = None
        
    def load_data(self):
        try:
            if self.sample_size:
                print(f"Loading sample of {self.sample_size:,} rows...")
                self.df = pd.read_csv(self.file_path, nrows=self.sample_size)
            else:
                print("Loading full dataset...")
                self.df = pd.read_csv(self.file_path)
            
            print(f"Data loaded successfully!")
            print(f"Dataset shape: {self.df.shape[0]:,} rows × {self.df.shape[1]} columns")
            return True
            
        except Exception as e:
            print(f"Error loading data: {e}")
            return False
    
    def preprocess_data(self):
        """Perform all preprocessing steps"""
        print("\n=== Starting Data Preprocessing ===")
        
        if self.df is None:
            print("No data loaded. Please load data first.")
            return None
        
        # Create a copy for processing
        self.processed_df = self.df.copy()
        
        # Step 1: Convert FL_DATE to datetime
        self.convert_flight_date()
        
        # Step 2: Create TotalDelay column
        self.create_total_delay_column()
        
        # Step 3: Add Carrier Name column
        self.add_carrier_name_column()
        
        # Step 4: Add Origin_City and Dest_City columns (already present in this dataset)
        self.add_city_columns()
        
        # Step 5: Clean and validate data
        self.clean_data()
        
        print("\n=== Data Preprocessing Completed ===")
        return self.processed_df
    
    def convert_flight_date(self):
        """Convert FL_DATE from string to datetime type"""
        print("1. Converting FL_DATE to datetime...")
        
        # Check current format
        print(f"Original FL_DATE type: {self.processed_df['FL_DATE'].dtype}")
        print(f"Sample FL_DATE values: {self.processed_df['FL_DATE'].head().tolist()}")
        
        # Convert to datetime
        self.processed_df['FL_DATE'] = pd.to_datetime(self.processed_df['FL_DATE'])
        
        print(f"Converted FL_DATE type: {self.processed_df['FL_DATE'].dtype}")
        print(f"Date range: {self.processed_df['FL_DATE'].min()} to {self.processed_df['FL_DATE'].max()}")
    
    def create_total_delay_column(self):
        """Create TotalDelay column by summing DEP_DELAY and ARR_DELAY"""
        print("2. Creating TotalDelay column...")
        
        # Check for missing values
        dep_delay_nulls = self.processed_df['DEP_DELAY'].isnull().sum()
        arr_delay_nulls = self.processed_df['ARR_DELAY'].isnull().sum()
        
        print(f"DEP_DELAY null values: {dep_delay_nulls:,}")
        print(f"ARR_DELAY null values: {arr_delay_nulls:,}")
        
        # Create TotalDelay column (handle nulls by filling with 0)
        self.processed_df['TotalDelay'] = (
            self.processed_df['DEP_DELAY'].fillna(0) + 
            self.processed_df['ARR_DELAY'].fillna(0)
        )
        
        print(f"TotalDelay created successfully!")
        print(f"TotalDelay statistics:")
        print(self.processed_df['TotalDelay'].describe())
    
    def create_carrier_mapping(self):
        """Create mapping dictionary for carrier codes to full names"""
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
            'OH': 'PSA Airlines Inc.',
            'NK': 'Spirit Airlines',
            'F9': 'Frontier Airlines'
        }
        return carrier_mapping
    
    def add_carrier_name_column(self):
        """Add Carrier Name column mapping carrier codes to full names"""
        print("3. Adding Carrier Name column...")
        
        # Get carrier mapping
        carrier_mapping = self.create_carrier_mapping()
        
        # Create carrier name column
        self.processed_df['Carrier_Name'] = self.processed_df['MKT_UNIQUE_CARRIER'].map(carrier_mapping)
        
        # Fill missing values with original carrier code
        self.processed_df['Carrier_Name'] = self.processed_df['Carrier_Name'].fillna(
            self.processed_df['MKT_UNIQUE_CARRIER']
        )
        
        # Show carrier distribution
        carrier_counts = self.processed_df['Carrier_Name'].value_counts()
        print(f"Top 10 carriers by flight count:")
        print(carrier_counts.head(10))
    
    def add_city_columns(self):
        """Add Origin_City and Dest_City columns (already present in dataset)"""
        print("4. City columns already present in dataset...")
        
        # The dataset already has ORIGIN_CITY_NAME and DEST_CITY_NAME
        # Let's rename them for consistency
        self.processed_df['Origin_City'] = self.processed_df['ORIGIN_CITY_NAME']
        self.processed_df['Dest_City'] = self.processed_df['DEST_CITY_NAME']
        
        print(f"Origin cities: {self.processed_df['Origin_City'].nunique()} unique cities")
        print(f"Destination cities: {self.processed_df['Dest_City'].nunique()} unique cities")
        
        # Show top origin and destination cities
        print(f"\nTop 10 origin cities:")
        print(self.processed_df['Origin_City'].value_counts().head(10))
        
        print(f"\nTop 10 destination cities:")
        print(self.processed_df['Dest_City'].value_counts().head(10))
    
    def clean_data(self):
        """Clean and validate the preprocessed data"""
        print("5. Cleaning and validating data...")
        
        # Check for duplicate rows
        duplicates = self.processed_df.duplicated().sum()
        print(f"Duplicate rows: {duplicates:,}")
        
        # Remove duplicates if any
        if duplicates > 0:
            self.processed_df = self.processed_df.drop_duplicates()
            print(f"Removed {duplicates:,} duplicate rows")
        
        # Check data types
        print(f"\nFinal data types:")
        key_columns = ['FL_DATE', 'TotalDelay', 'Carrier_Name', 'Origin_City', 'Dest_City']
        for col in key_columns:
            if col in self.processed_df.columns:
                print(f"{col}: {self.processed_df[col].dtype}")
        
        # Check for null values in key columns
        print(f"\nNull values in key columns:")
        for col in key_columns:
            if col in self.processed_df.columns:
                null_count = self.processed_df[col].isnull().sum()
                print(f"{col}: {null_count:,}")
        
        print(f"\nFinal dataset shape: {self.processed_df.shape[0]:,} rows × {self.processed_df.shape[1]} columns")

class FlightDataEDA:
    def __init__(self, df):
        """Initialize EDA with processed dataframe"""
        self.df = df
        
    def basic_statistics(self):
        """Generate basic statistical summary"""
        print("\n=== BASIC STATISTICS ===")
        
        # Overall dataset info
        print(f"Dataset Overview:")
        print(f"Total flights: {len(self.df):,}")
        print(f"Date range: {self.df['FL_DATE'].min()} to {self.df['FL_DATE'].max()}")
        print(f"Unique carriers: {self.df['Carrier_Name'].nunique()}")
        print(f"Unique origin cities: {self.df['Origin_City'].nunique()}")
        print(f"Unique destination cities: {self.df['Dest_City'].nunique()}")
        
        # Delay statistics
        print(f"\nDelay Statistics:")
        print(f"Average departure delay: {self.df['DEP_DELAY'].mean():.2f} minutes")
        print(f"Average arrival delay: {self.df['ARR_DELAY'].mean():.2f} minutes")
        print(f"Average total delay: {self.df['TotalDelay'].mean():.2f} minutes")
        
        # On-time performance
        on_time_dep = (self.df['DEP_DELAY'] <= 0).sum() / len(self.df) * 100
        on_time_arr = (self.df['ARR_DELAY'] <= 0).sum() / len(self.df) * 100
        print(f"On-time departure rate: {on_time_dep:.2f}%")
        print(f"On-time arrival rate: {on_time_arr:.2f}%")
    
    def create_visualizations(self):
       
        fig = plt.figure(figsize=(20, 24))
        
        plt.subplot(4, 3, 1)
        plt.hist(self.df['TotalDelay'].clip(upper=200), bins=50, alpha=0.7, edgecolor='black')
        plt.title('Distribution of Total Flight Delays', fontsize=14, fontweight='bold')
        plt.xlabel('Total Delay (minutes)')
        plt.ylabel('Frequency')
        plt.axvline(self.df['TotalDelay'].mean(), color='red', linestyle='--', 
                   label=f'Mean: {self.df["TotalDelay"].mean():.1f} min')
        plt.legend()
        
        plt.subplot(4, 3, 2)
        day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        delay_by_day = self.df.groupby('DAY_OF_WEEK')['TotalDelay'].mean().reindex(range(1, 8))
        plt.bar(range(1, 8), delay_by_day, alpha=0.7)
        plt.title('Average Delay by Day of Week', fontsize=14, fontweight='bold')
        plt.xlabel('Day of Week')
        plt.ylabel('Average Delay (minutes)')
        plt.xticks(range(1, 8), day_names)
        
        plt.subplot(4, 3, 3)
        top_carriers = self.df['Carrier_Name'].value_counts().head(10)
        plt.barh(range(len(top_carriers)), top_carriers.values, alpha=0.7)
        plt.title('Top 10 Carriers by Flight Count', fontsize=14, fontweight='bold')
        plt.xlabel('Number of Flights')
        plt.yticks(range(len(top_carriers)), top_carriers.index)
        
        plt.subplot(4, 3, 4)
        carrier_delays = self.df.groupby('Carrier_Name')['TotalDelay'].mean().sort_values(ascending=False).head(10)
        plt.barh(range(len(carrier_delays)), carrier_delays.values, alpha=0.7)
        plt.title('Average Delay by Top 10 Carriers', fontsize=14, fontweight='bold')
        plt.xlabel('Average Delay (minutes)')
        plt.yticks(range(len(carrier_delays)), carrier_delays.index)
        
        plt.subplot(4, 3, 5)
        plt.scatter(self.df['DISTANCE'], self.df['TotalDelay'], alpha=0.3, s=1)
        plt.title('Flight Distance vs Total Delay', fontsize=14, fontweight='bold')
        plt.xlabel('Distance (miles)')
        plt.ylabel('Total Delay (minutes)')
        plt.ylim(0, 300)  # Limit y-axis for better visualization
        
        plt.subplot(4, 3, 6)
        plt.hist(self.df['DEP_DELAY'].clip(lower=-50, upper=200), bins=50, alpha=0.7, edgecolor='black')
        plt.title('Distribution of Departure Delays', fontsize=14, fontweight='bold')
        plt.xlabel('Departure Delay (minutes)')
        plt.ylabel('Frequency')
        plt.axvline(0, color='red', linestyle='--', label='On-time')
        plt.legend()
        
        plt.subplot(4, 3, 7)
        plt.hist(self.df['ARR_DELAY'].clip(lower=-50, upper=200), bins=50, alpha=0.7, edgecolor='black')
        plt.title('Distribution of Arrival Delays', fontsize=14, fontweight='bold')
        plt.xlabel('Arrival Delay (minutes)')
        plt.ylabel('Frequency')
        plt.axvline(0, color='red', linestyle='--', label='On-time')
        plt.legend()
    
        plt.subplot(4, 3, 8)
        top_origins = self.df['Origin_City'].value_counts().head(10)
        plt.barh(range(len(top_origins)), top_origins.values, alpha=0.7)
        plt.title('Top 10 Origin Cities', fontsize=14, fontweight='bold')
        plt.xlabel('Number of Flights')
        plt.yticks(range(len(top_origins)), [city.split(',')[0] for city in top_origins.index])
        
        plt.subplot(4, 3, 9)
        top_dests = self.df['Dest_City'].value_counts().head(10)
        plt.barh(range(len(top_dests)), top_dests.values, alpha=0.7)
        plt.title('Top 10 Destination Cities', fontsize=14, fontweight='bold')
        plt.xlabel('Number of Flights')
        plt.yticks(range(len(top_dests)), [city.split(',')[0] for city in top_dests.index])
        
        plt.subplot(4, 3, 10)
        delay_types = ['CARRIER_DELAY', 'WEATHER_DELAY', 'NAS_DELAY', 'SECURITY_DELAY', 'LATE_AIRCRAFT_DELAY']
        delay_type_means = []
        delay_type_labels = ['Carrier', 'Weather', 'NAS', 'Security', 'Late Aircraft']
        
        for delay_type in delay_types:
            if delay_type in self.df.columns:
                mean_delay = self.df[delay_type].fillna(0).mean()
                delay_type_means.append(mean_delay)
            else:
                delay_type_means.append(0)
        
        plt.bar(delay_type_labels, delay_type_means, alpha=0.7)
        plt.title('Average Delay by Type', fontsize=14, fontweight='bold')
        plt.xlabel('Delay Type')
        plt.ylabel('Average Delay (minutes)')
        plt.xticks(rotation=45)
        
        # 12. On-time Performance by Carrier
        plt.subplot(4, 3, 11)
        carrier_on_time = self.df.groupby('Carrier_Name').apply(
            lambda x: (x['ARR_DELAY'] <= 0).sum() / len(x) * 100
        ).sort_values(ascending=False).head(10)
        
        plt.barh(range(len(carrier_on_time)), carrier_on_time.values, alpha=0.7)
        plt.title('On-time Performance by Top 10 Carriers', fontsize=14, fontweight='bold')
        plt.xlabel('On-time Percentage (%)')
        plt.yticks(range(len(carrier_on_time)), carrier_on_time.index)
        
        plt.tight_layout()
        plt.savefig('flight_delay_eda_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Visualizations saved as 'flight_delay_eda_analysis.png'")
    
    def generate_correlation_matrix(self):
        """Generate correlation matrix for numerical columns"""
        print("\n=== CORRELATION ANALYSIS ===")
        
        # Select numerical columns
        numerical_cols = ['DEP_DELAY', 'ARR_DELAY', 'TotalDelay', 'DISTANCE', 
                         'CRS_ELAPSED_TIME', 'ACTUAL_ELAPSED_TIME', 'AIR_TIME']
        
        # Filter to existing columns
        numerical_cols = [col for col in numerical_cols if col in self.df.columns]
        
        # Calculate correlation matrix
        corr_matrix = self.df[numerical_cols].corr()
        
        # Create heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
                   square=True, fmt='.2f', cbar_kws={'shrink': 0.8})
        plt.title('Correlation Matrix of Flight Delay Variables', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Correlation matrix saved as 'correlation_matrix.png'")
        
        # Print top correlations
        print("\nTop correlations with TotalDelay:")
        total_delay_corr = corr_matrix['TotalDelay'].abs().sort_values(ascending=False)
        for var, corr in total_delay_corr.items():
            if var != 'TotalDelay':
                print(f"{var}: {corr:.3f}")
    
    def generate_summary_report(self):
        """Generate a comprehensive summary report"""
        print("\n" + "="*60)
        print("FLIGHT DELAY ANALYSIS SUMMARY REPORT")
        print("="*60)
        
        # Dataset overview
        print(f"\n1. DATASET OVERVIEW:")
        print(f"   • Total flights analyzed: {len(self.df):,}")
        print(f"   • Date range: {self.df['FL_DATE'].min().strftime('%Y-%m-%d')} to {self.df['FL_DATE'].max().strftime('%Y-%m-%d')}")
        print(f"   • Unique carriers: {self.df['Carrier_Name'].nunique()}")
        print(f"   • Unique routes: {self.df.groupby(['Origin_City', 'Dest_City']).ngroups:,}")
        
        # Delay statistics
        print(f"\n2. DELAY STATISTICS:")
        print(f"   • Average total delay: {self.df['TotalDelay'].mean():.1f} minutes")
        print(f"   • Median total delay: {self.df['TotalDelay'].median():.1f} minutes")
        print(f"   • 95th percentile delay: {self.df['TotalDelay'].quantile(0.95):.1f} minutes")
        print(f"   • Maximum delay: {self.df['TotalDelay'].max():.1f} minutes")
        
        # On-time performance
        on_time_rate = (self.df['ARR_DELAY'] <= 0).mean() * 100
        print(f"   • Overall on-time arrival rate: {on_time_rate:.1f}%")
        
        # Worst performing carrier
        worst_carrier = self.df.groupby('Carrier_Name')['TotalDelay'].mean().idxmax()
        worst_delay = self.df.groupby('Carrier_Name')['TotalDelay'].mean().max()
        print(f"   • Worst performing carrier: {worst_carrier} ({worst_delay:.1f} min avg)")
        
        # Best performing carrier
        best_carrier = self.df.groupby('Carrier_Name')['TotalDelay'].mean().idxmin()
        best_delay = self.df.groupby('Carrier_Name')['TotalDelay'].mean().min()
        print(f"   • Best performing carrier: {best_carrier} ({best_delay:.1f} min avg)")
        
        # Worst day of week
        worst_day = self.df.groupby('DAY_OF_WEEK')['TotalDelay'].mean().idxmax()
        day_names = {1: 'Monday', 2: 'Tuesday', 3: 'Wednesday', 4: 'Thursday', 
                    5: 'Friday', 6: 'Saturday', 7: 'Sunday'}
        worst_day_delay = self.df.groupby('DAY_OF_WEEK')['TotalDelay'].mean().max()
        print(f"   • Worst day of week: {day_names[worst_day]} ({worst_day_delay:.1f} min avg)")
        
        # Busiest route
        busiest_route = self.df.groupby(['Origin_City', 'Dest_City']).size().idxmax()
        route_count = self.df.groupby(['Origin_City', 'Dest_City']).size().max()
        print(f"   • Busiest route: {busiest_route[0]} -> {busiest_route[1]} ({route_count:,} flights)")
        
        print(f"\n3. KEY INSIGHTS:")
        print(f"   • Flight delays are common, with only {on_time_rate:.1f}% arriving on time")
        print(f"   • There is significant variation in performance across carriers")
        print(f"   • Day of week appears to influence delay patterns")
        print(f"   • Distance and delays show some correlation")
        
        print("\n" + "="*60)

def main():
    """Main function to execute preprocessing and EDA"""
    print("Flight Delay Data Preprocessing and EDA")
    print("="*50)
    
    # Initialize processor
    file_path = "T_ONTIME_MARKETING.csv"
    
    # Check file size and decide on sampling
    try:
        file_size = pd.read_csv(file_path, nrows=1).memory_usage(deep=True).sum()
        print(f"File detected. Starting with a sample for initial analysis...")
        
        # Start with a reasonable sample size for EDA
        processor = FlightDataProcessor(file_path, sample_size=100000)
        
    except Exception as e:
        print(f"Error: {e}")
        return
    
    # Load and preprocess data
    if not processor.load_data():
        return
    
    # Perform preprocessing
    processed_df = processor.preprocess_data()
    
    if processed_df is None:
        return
    
    # Save preprocessed data
    output_file = "flight_data_preprocessed.csv"
    processed_df.to_csv(output_file, index=False)
    print(f"\nPreprocessed data saved to: {output_file}")
    
    # Initialize EDA
    eda = FlightDataEDA(processed_df)
    
    # Perform EDA
    eda.basic_statistics()
    eda.create_visualizations()
    eda.generate_correlation_matrix()
    eda.generate_summary_report()
    
    print(f"\n=== Analysis Complete ===")
    print(f"Generated files:")
    print(f"• {output_file} - Preprocessed data")
    print(f"• flight_delay_eda_analysis.png - Main visualizations")
    print(f"• correlation_matrix.png - Correlation analysis")

if __name__ == "__main__":
    main()
