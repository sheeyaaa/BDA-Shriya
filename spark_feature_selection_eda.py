from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.stat import Correlation
from pyspark.ml.regression import LinearRegression
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import builtins
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('default')
sns.set_palette("husl")

class SparkFlightDataProcessor:
    def __init__(self, file_path, sample_size=None):
        """Initialize Spark Flight Data Processor"""
        self.file_path = file_path
        self.sample_size = sample_size
        self.spark = None
        self.df = None
        self.processed_df = None
        
    def create_spark_session(self):
        """Create and configure Spark session"""
        print("Setting up Spark environment...")
        import os
        import sys
        
        # Configure Spark for Windows (avoid Hadoop dependency)
        os.environ['PYSPARK_PYTHON'] = sys.executable
        os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable
        
        self.spark = SparkSession.builder \
            .appName("FlightDelayFeatureSelectionEDA") \
            .config("spark.sql.adaptive.enabled", "true") \
            .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
            .config("spark.driver.memory", "2g") \
            .config("spark.executor.memory", "2g") \
            .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
            .getOrCreate()
        
        # Set log level to reduce verbosity
        self.spark.sparkContext.setLogLevel("WARN")
        print("Spark session created successfully!")
        return self.spark
    
    def load_data(self):
        """Load the flight data into Spark DataFrame"""
        print("Loading flight data into Spark...")
        try:
            if self.sample_size:
                print(f"Loading sample of {self.sample_size:,} rows...")
                # Read full CSV first, then sample
                df_temp = self.spark.read.csv(self.file_path, header=True, inferSchema=True)
                self.df = df_temp.limit(self.sample_size)
            else:
                print("Loading full dataset...")
                self.df = self.spark.read.csv(self.file_path, header=True, inferSchema=True)
            
            print(f"Data loaded successfully!")
            print(f"Dataset shape: {self.df.count():,} rows")
            print(f"Number of columns: {len(self.df.columns)}")
            return True
            
        except Exception as e:
            print(f"Error loading data: {e}")
            return False
    
    def preprocess_data(self):
        """Perform all preprocessing steps (same logic as pandas version)"""
        print("\n=== Starting Data Preprocessing ===")
        
        if self.df is None:
            print("No data loaded. Please load data first.")
            return None
        
        # Create a copy for processing
        self.processed_df = self.df
        
        # Step 1: Convert FL_DATE to date type
        self.convert_flight_date()
        
        # Step 2: Create TotalDelay column
        self.create_total_delay_column()
        
        # Step 3: Add Carrier Name column
        self.add_carrier_name_column()
        
        # Step 4: Add Origin_City and Dest_City columns
        self.add_city_columns()
        
        # Step 5: Clean and validate data
        self.clean_data()
        
        print("\n=== Data Preprocessing Completed ===")
        return self.processed_df
    
    def convert_flight_date(self):
        """Convert FL_DATE from string to date type"""
        print("1. Converting FL_DATE to date type...")
        
        # Store original column name
        original_col = "FL_DATE"
        
        # Convert to date type - try primary format first
        self.processed_df = self.processed_df.withColumn(
            "FL_DATE", 
            to_date(col(original_col), "M/d/yyyy h:mm:ss a")
        )
        
        # Check if conversion was successful
        null_count = self.processed_df.filter(col("FL_DATE").isNull()).count()
        total_count = self.processed_df.count()
        
        if null_count > 0 and null_count < total_count * 0.5:
            print(f"Warning: {null_count} dates could not be parsed, but continuing with available data")
        elif null_count == total_count:
            # Try alternative format if all failed
            print("Primary format failed, trying alternative format...")
            self.processed_df = self.processed_df.withColumn(
                "FL_DATE", 
                to_date(col(original_col), "yyyy-MM-dd")
            )
        
        # Show date range
        date_range = self.processed_df.agg(
            min("FL_DATE").alias("min_date"),
            max("FL_DATE").alias("max_date")
        ).collect()[0]
        
        print(f"Date range: {date_range['min_date']} to {date_range['max_date']}")
    
    def create_total_delay_column(self):
        """Create TotalDelay column by summing DEP_DELAY and ARR_DELAY"""
        print("2. Creating TotalDelay column...")
        
        # Check for null values
        dep_delay_nulls = self.processed_df.filter(col("DEP_DELAY").isNull()).count()
        arr_delay_nulls = self.processed_df.filter(col("ARR_DELAY").isNull()).count()
        
        print(f"DEP_DELAY null values: {dep_delay_nulls:,}")
        print(f"ARR_DELAY null values: {arr_delay_nulls:,}")
        
        # Create TotalDelay column (handle nulls by filling with 0)
        self.processed_df = self.processed_df.withColumn(
            "TotalDelay",
            coalesce(col("DEP_DELAY"), lit(0)) + coalesce(col("ARR_DELAY"), lit(0))
        )
        
        # Show statistics
        delay_stats = self.processed_df.agg(
            avg("TotalDelay").alias("mean"),
            min("TotalDelay").alias("min"),
            max("TotalDelay").alias("max"),
            stddev("TotalDelay").alias("std")
        ).collect()[0]
        
        print(f"TotalDelay statistics:")
        print(f"  Mean: {delay_stats['mean']:.2f}")
        print(f"  Min: {delay_stats['min']:.2f}")
        print(f"  Max: {delay_stats['max']:.2f}")
        print(f"  Std: {delay_stats['std']:.2f}")
    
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
            'OH': 'PSA Airlines Inc.'
        }
        return carrier_mapping
    
    def add_carrier_name_column(self):
        """Add Carrier Name column mapping carrier codes to full names"""
        print("3. Adding Carrier Name column...")
        
        # Get carrier mapping
        carrier_mapping = self.create_carrier_mapping()
        
        # Create mapping expression
        carrier_expr = when(col("MKT_UNIQUE_CARRIER") == "AS", "Alaska Airlines Inc.") \
            .when(col("MKT_UNIQUE_CARRIER") == "AA", "American Airlines Inc.") \
            .when(col("MKT_UNIQUE_CARRIER") == "DL", "Delta Air Lines Inc.") \
            .when(col("MKT_UNIQUE_CARRIER") == "UA", "United Air Lines Inc.") \
            .when(col("MKT_UNIQUE_CARRIER") == "WN", "Southwest Airlines Co.") \
            .when(col("MKT_UNIQUE_CARRIER") == "B6", "JetBlue Airways") \
            .when(col("MKT_UNIQUE_CARRIER") == "NK", "Spirit Air Lines") \
            .when(col("MKT_UNIQUE_CARRIER") == "F9", "Frontier Airlines Inc.") \
            .when(col("MKT_UNIQUE_CARRIER") == "G4", "Allegiant Air") \
            .when(col("MKT_UNIQUE_CARRIER") == "HA", "Hawaiian Airlines Inc.") \
            .otherwise(col("MKT_UNIQUE_CARRIER"))
        
        self.processed_df = self.processed_df.withColumn("Carrier_Name", carrier_expr)
        
        # Show carrier distribution
        carrier_counts = self.processed_df.groupBy("Carrier_Name").count() \
            .orderBy(col("count").desc()).limit(10)
        
        print("Top 10 carriers by flight count:")
        carrier_counts.show(truncate=False)
    
    def add_city_columns(self):
        """Add Origin_City and Dest_City columns"""
        print("4. Adding city columns...")
        
        # The dataset already has ORIGIN_CITY_NAME and DEST_CITY_NAME
        self.processed_df = self.processed_df.withColumn(
            "Origin_City", col("ORIGIN_CITY_NAME")
        ).withColumn(
            "Dest_City", col("DEST_CITY_NAME")
        )
        
        # Count unique cities
        origin_count = self.processed_df.select("Origin_City").distinct().count()
        dest_count = self.processed_df.select("Dest_City").distinct().count()
        
        print(f"Unique origin cities: {origin_count}")
        print(f"Unique destination cities: {dest_count}")
        
        # Show top cities
        print("Top 10 origin cities:")
        self.processed_df.groupBy("Origin_City").count() \
            .orderBy(col("count").desc()).limit(10).show(truncate=False)
    
    def clean_data(self):
        """Clean and validate the preprocessed data"""
        print("5. Cleaning and validating data...")
        
        # Remove duplicates
        before_count = self.processed_df.count()
        self.processed_df = self.processed_df.dropDuplicates()
        after_count = self.processed_df.count()
        
        print(f"Removed {before_count - after_count:,} duplicate rows")
        print(f"Final dataset shape: {after_count:,} rows")
        
        # Check null values in key columns
        key_columns = ["FL_DATE", "TotalDelay", "Carrier_Name", "Origin_City", "Dest_City"]
        print("\nNull values in key columns:")
        for col_name in key_columns:
            null_count = self.processed_df.filter(col(col_name).isNull()).count()
            print(f"  {col_name}: {null_count:,}")

class FeatureSelector:
    def __init__(self, spark_df, target_column="TotalDelay"):
        """Initialize Feature Selector"""
        self.df = spark_df
        self.target_column = target_column
        self.selected_features = []
        self.feature_scores = {}
        
    def get_numerical_columns(self):
        """Get list of numerical columns for feature selection"""
        numerical_cols = []
        for field in self.df.schema.fields:
            if isinstance(field.dataType, (IntegerType, DoubleType, FloatType, LongType)):
                if field.name != self.target_column:
                    numerical_cols.append(field.name)
        return numerical_cols
    
    def calculate_variance(self, threshold=0.01):
        """Remove low variance features"""
        print("\n=== Variance-Based Feature Selection ===")
        numerical_cols = self.get_numerical_columns()
        
        # Calculate variance for each numerical column
        variance_stats = {}
        for col_name in numerical_cols:
            try:
                # Filter out nulls before calculating variance
                variance_result = self.df.select(
                    variance(col(col_name)).alias("var")
                ).collect()[0]["var"]
                
                if variance_result is not None and not np.isnan(variance_result):
                    variance_stats[col_name] = variance_result
            except Exception as e:
                continue
        
        # Filter features with variance above threshold
        high_variance_features = {
            k: v for k, v in variance_stats.items() 
            if v is not None and v > threshold
        }
        
        print(f"Features with variance > {threshold}:")
        if len(high_variance_features) > 0:
            for feat, var in sorted(high_variance_features.items(), key=lambda x: x[1], reverse=True)[:15]:
                print(f"  {feat}: {var:.4f}")
        else:
            print("  No features found with variance above threshold")
            # Return all features with any variance
            high_variance_features = variance_stats
        
        return list(high_variance_features.keys())
    
    def calculate_correlation_with_target(self, correlation_threshold=0.01):
        """Select features based on correlation with target variable"""
        print("\n=== Correlation-Based Feature Selection ===")
        numerical_cols = self.get_numerical_columns()
        
        # Filter out features with too many nulls
        valid_cols = []
        for col_name in numerical_cols:
            null_count = self.df.filter(col(col_name).isNull()).count()
            total_count = self.df.count()
            null_percentage = (null_count / total_count) * 100
            
            if null_percentage < 50:  # Keep features with less than 50% nulls
                valid_cols.append(col_name)
        
        print(f"Valid numerical features: {len(valid_cols)}")
        
        # Calculate correlation with target
        correlations = {}
        
        for col_name in valid_cols:
            try:
                # Calculate correlation using Spark's corr function
                # Filter out nulls for both columns
                corr_result = self.df.select(
                    corr(col(col_name), col(self.target_column)).alias("correlation")
                ).collect()[0]
                
                if corr_result['correlation'] is not None and not np.isnan(corr_result['correlation']):
                    correlations[col_name] = abs(corr_result['correlation'])
            except Exception as e:
                # Skip this feature if correlation calculation fails
                continue
        
        # Select features with correlation above threshold
        selected_features = {
            k: v for k, v in correlations.items() 
            if v > correlation_threshold
        }
        
        print(f"\nFeatures with |correlation| > {correlation_threshold} with {self.target_column}:")
        if len(selected_features) > 0:
            for feat, corr in sorted(selected_features.items(), key=lambda x: x[1], reverse=True)[:15]:
                print(f"  {feat}: {corr:.4f}")
        else:
            print("  No features found with correlation above threshold")
            # Return top features by correlation even if below threshold
            if len(correlations) > 0:
                sorted_corr = sorted(correlations.items(), key=lambda x: x[1], reverse=True)
                selected_features = dict(sorted_corr[:10])  # Top 10 by correlation
                print(f"  Selecting top 10 features by correlation:")
                for feat, corr in selected_features.items():
                    print(f"    {feat}: {corr:.4f}")
        
        self.feature_scores = correlations
        return list(selected_features.keys()) if len(selected_features) > 0 else list(correlations.keys())[:10]
    
    def select_features(self, method="combined", variance_threshold=0.01, correlation_threshold=0.01):
        """Select features using specified method"""
        print(f"\n=== Feature Selection using {method} method ===")
        
        if method == "variance":
            self.selected_features = self.calculate_variance(variance_threshold)
        elif method == "correlation":
            self.selected_features = self.calculate_correlation_with_target(correlation_threshold)
        elif method == "combined":
            # Use both methods
            variance_features = self.calculate_variance(variance_threshold)
            correlation_features = self.calculate_correlation_with_target(correlation_threshold)
            
            # Combine: features that appear in both or have high correlation
            if len(variance_features) > 0 and len(correlation_features) > 0:
                self.selected_features = list(set(variance_features) & set(correlation_features))
                
                # Also include high correlation features from variance set
                if len(self.feature_scores) > 0:
                    high_corr_features = [
                        k for k, v in self.feature_scores.items() 
                        if v > 0.05 and k in variance_features
                    ]
                    self.selected_features.extend(high_corr_features)
                    self.selected_features = list(set(self.selected_features))
            elif len(correlation_features) > 0:
                # If variance failed, use correlation
                self.selected_features = correlation_features[:15]  # Top 15
            elif len(variance_features) > 0:
                # If correlation failed, use variance
                self.selected_features = variance_features[:15]  # Top 15
            else:
                # Fallback: use key delay-related features
                print("Warning: Feature selection returned no features, using default features")
                default_features = ['DEP_DELAY', 'ARR_DELAY', 'DISTANCE', 'CRS_ELAPSED_TIME', 
                                   'ACTUAL_ELAPSED_TIME', 'AIR_TIME', 'TAXI_OUT', 'TAXI_IN']
                self.selected_features = [f for f in default_features if f in self.df.columns]
        
        # Ensure we have at least some features
        if len(self.selected_features) == 0:
            print("Warning: No features selected, using default delay-related features")
            default_features = ['DEP_DELAY', 'ARR_DELAY', 'DISTANCE', 'CRS_ELAPSED_TIME']
            self.selected_features = [f for f in default_features if f in self.df.columns]
        
        print(f"\nSelected {len(self.selected_features)} features:")
        for feat in sorted(self.selected_features):
            print(f"  - {feat}")
        
        return self.selected_features
    
    def get_selected_dataframe(self):
        """Return DataFrame with only selected features"""
        selected_cols = self.selected_features + [self.target_column]
        
        # Add categorical columns that might be useful for EDA
        categorical_cols = ["FL_DATE", "Carrier_Name", "Origin_City", "Dest_City", "DAY_OF_WEEK", 
                           "DEP_DELAY", "ARR_DELAY", "DISTANCE"]
        for col_name in categorical_cols:
            if col_name in self.df.columns and col_name not in selected_cols:
                selected_cols.append(col_name)
        
        # Ensure all columns exist
        available_cols = [col for col in selected_cols if col in self.df.columns]
        
        return self.df.select(available_cols)

class SparkEDA:
    def __init__(self, spark_df, selected_features, target_column="TotalDelay"):
        """Initialize EDA with Spark DataFrame"""
        self.df = spark_df
        self.selected_features = selected_features
        self.target_column = target_column
        
    def basic_statistics(self):
        """Generate basic statistical summary"""
        print("\n=== BASIC STATISTICS ===")
        
        # Overall dataset info
        total_flights = self.df.count()
        print(f"Total flights: {total_flights:,}")
        
        # Date range
        date_range = self.df.agg(
            min("FL_DATE").alias("min_date"),
            max("FL_DATE").alias("max_date")
        ).collect()[0]
        print(f"Date range: {date_range['min_date']} to {date_range['max_date']}")
        
        # Unique values
        unique_carriers = self.df.select("Carrier_Name").distinct().count()
        unique_origins = self.df.select("Origin_City").distinct().count()
        unique_dests = self.df.select("Dest_City").distinct().count()
        
        print(f"Unique carriers: {unique_carriers}")
        print(f"Unique origin cities: {unique_origins}")
        print(f"Unique destination cities: {unique_dests}")
        
        # Delay statistics
        delay_stats = self.df.agg(
            avg(self.target_column).alias("mean"),
            min(self.target_column).alias("min"),
            max(self.target_column).alias("max"),
            stddev(self.target_column).alias("std"),
            percentile_approx(self.target_column, 0.5).alias("median"),
            percentile_approx(self.target_column, 0.25).alias("q25"),
            percentile_approx(self.target_column, 0.75).alias("q75")
        ).collect()[0]
        
        print(f"\nDelay Statistics for {self.target_column}:")
        print(f"  Mean: {delay_stats['mean']:.2f} minutes")
        print(f"  Median: {delay_stats['median']:.2f} minutes")
        print(f"  Min: {delay_stats['min']:.2f} minutes")
        print(f"  Max: {delay_stats['max']:.2f} minutes")
        print(f"  Std: {delay_stats['std']:.2f} minutes")
        print(f"  Q25: {delay_stats['q25']:.2f} minutes")
        print(f"  Q75: {delay_stats['q75']:.2f} minutes")
        
        # On-time performance
        dep_delay_col = "DEP_DELAY" if "DEP_DELAY" in [f.name for f in self.df.schema.fields] else self.target_column
        arr_delay_col = "ARR_DELAY" if "ARR_DELAY" in [f.name for f in self.df.schema.fields] else self.target_column
        
        on_time_dep = self.df.filter(col(dep_delay_col) <= 0).count() / total_flights * 100
        on_time_arr = self.df.filter(col(arr_delay_col) <= 0).count() / total_flights * 100
        
        print(f"\nOn-time Performance:")
        print(f"  On-time departure rate: {on_time_dep:.2f}%")
        print(f"  On-time arrival rate: {on_time_arr:.2f}%")
    
    def analyze_by_carrier(self):
        """Analyze delays by carrier"""
        print("\n=== CARRIER ANALYSIS ===")
        
        carrier_stats = self.df.groupBy("Carrier_Name").agg(
            count("*").alias("flight_count"),
            avg(self.target_column).alias("avg_delay"),
            stddev(self.target_column).alias("std_delay"),
            min(self.target_column).alias("min_delay"),
            max(self.target_column).alias("max_delay")
        ).orderBy(col("avg_delay").desc())
        
        print("Carrier Performance (sorted by average delay):")
        carrier_stats.show(truncate=False)
        
        return carrier_stats
    
    def analyze_by_day_of_week(self):
        """Analyze delays by day of week"""
        print("\n=== DAY OF WEEK ANALYSIS ===")
        
        day_names = {1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday",
                    5: "Friday", 6: "Saturday", 7: "Sunday"}
        
        day_stats = self.df.groupBy("DAY_OF_WEEK").agg(
            count("*").alias("flight_count"),
            avg(self.target_column).alias("avg_delay"),
            stddev(self.target_column).alias("std_delay")
        ).orderBy("DAY_OF_WEEK")
        
        print("Day of Week Performance:")
        day_stats.show(truncate=False)
        
        return day_stats
    
    def create_visualizations(self, sample_size=50000):
        """Create visualizations by converting to pandas (sampled)"""
        print("\n=== CREATING VISUALIZATIONS ===")
        print(f"Sampling {sample_size:,} rows for visualization...")
        
        # Sample data for visualization
        total_count = self.df.count()
        if total_count > 0:
            sample_fraction = sample_size / total_count if sample_size < total_count else 1.0
        else:
            sample_fraction = 1.0
        df_sample = self.df.sample(False, sample_fraction)
        df_pandas = df_sample.toPandas()
        
        # Create visualizations
        fig = plt.figure(figsize=(20, 16))
        
        # 1. Delay Distribution
        plt.subplot(3, 3, 1)
        plt.hist(df_pandas[self.target_column].clip(upper=200, lower=-100), bins=50, alpha=0.7, edgecolor='black')
        plt.title('Distribution of Total Flight Delays', fontsize=12, fontweight='bold')
        plt.xlabel('Total Delay (minutes)')
        plt.ylabel('Frequency')
        plt.axvline(df_pandas[self.target_column].mean(), color='red', linestyle='--', 
                   label=f'Mean: {df_pandas[self.target_column].mean():.1f} min')
        plt.legend()
        
        # 2. Delay by Day of Week
        plt.subplot(3, 3, 2)
        day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        if 'DAY_OF_WEEK' in df_pandas.columns:
            delay_by_day = df_pandas.groupby('DAY_OF_WEEK')[self.target_column].mean().reindex(range(1, 8))
            plt.bar(range(1, 8), delay_by_day, alpha=0.7)
            plt.title('Average Delay by Day of Week', fontsize=12, fontweight='bold')
            plt.xlabel('Day of Week')
            plt.ylabel('Average Delay (minutes)')
            plt.xticks(range(1, 8), day_names)
        
        # 3. Top Carriers by Flight Count
        plt.subplot(3, 3, 3)
        if 'Carrier_Name' in df_pandas.columns:
            top_carriers = df_pandas['Carrier_Name'].value_counts().head(10)
            plt.barh(range(len(top_carriers)), top_carriers.values, alpha=0.7)
            plt.title('Top 10 Carriers by Flight Count', fontsize=12, fontweight='bold')
            plt.xlabel('Number of Flights')
            plt.yticks(range(len(top_carriers)), top_carriers.index)
        
        # 4. Average Delay by Carrier
        plt.subplot(3, 3, 4)
        if 'Carrier_Name' in df_pandas.columns:
            carrier_delays = df_pandas.groupby('Carrier_Name')[self.target_column].mean().sort_values(ascending=False).head(10)
            plt.barh(range(len(carrier_delays)), carrier_delays.values, alpha=0.7)
            plt.title('Average Delay by Top 10 Carriers', fontsize=12, fontweight='bold')
            plt.xlabel('Average Delay (minutes)')
            plt.yticks(range(len(carrier_delays)), carrier_delays.index)
        
        # 5. Feature correlations
        plt.subplot(3, 3, 5)
        if len(self.selected_features) > 0:
            numeric_features = [f for f in self.selected_features if f in df_pandas.columns]
            if len(numeric_features) > 1:
                corr_matrix = df_pandas[numeric_features + [self.target_column]].corr()
                sns.heatmap(corr_matrix[[self.target_column]].sort_values(self.target_column, ascending=False),
                           annot=True, cmap='coolwarm', center=0, fmt='.2f')
                plt.title('Feature Correlations with Target', fontsize=12, fontweight='bold')
        
        # 6. Distance vs Delay (if available)
        plt.subplot(3, 3, 6)
        if 'DISTANCE' in df_pandas.columns:
            plt.scatter(df_pandas['DISTANCE'], df_pandas[self.target_column], alpha=0.3, s=1)
            plt.title('Flight Distance vs Total Delay', fontsize=12, fontweight='bold')
            plt.xlabel('Distance (miles)')
            plt.ylabel('Total Delay (minutes)')
            plt.ylim(-50, 200)
        
        # 7. Top Origin Cities
        plt.subplot(3, 3, 7)
        if 'Origin_City' in df_pandas.columns:
            top_origins = df_pandas['Origin_City'].value_counts().head(10)
            plt.barh(range(len(top_origins)), top_origins.values, alpha=0.7)
            plt.title('Top 10 Origin Cities', fontsize=12, fontweight='bold')
            plt.xlabel('Number of Flights')
            plt.yticks(range(len(top_origins)), [city.split(',')[0] for city in top_origins.index])
        
        # 8. Top Destination Cities
        plt.subplot(3, 3, 8)
        if 'Dest_City' in df_pandas.columns:
            top_dests = df_pandas['Dest_City'].value_counts().head(10)
            plt.barh(range(len(top_dests)), top_dests.values, alpha=0.7)
            plt.title('Top 10 Destination Cities', fontsize=12, fontweight='bold')
            plt.xlabel('Number of Flights')
            plt.yticks(range(len(top_dests)), [city.split(',')[0] for city in top_dests.index])
        
        # 9. Selected Features Importance
        plt.subplot(3, 3, 9)
        if len(self.selected_features) > 0:
            feature_counts = pd.Series(self.selected_features[:10])
            plt.barh(range(len(feature_counts)), [1] * len(feature_counts), alpha=0.7)
            plt.title('Selected Features (Top 10)', fontsize=12, fontweight='bold')
            plt.xlabel('Selected')
            plt.yticks(range(len(feature_counts)), feature_counts.values)
        
        plt.tight_layout()
        plt.savefig('spark_feature_selection_eda.png', dpi=300, bbox_inches='tight')
        print("Visualizations saved as 'spark_feature_selection_eda.png'")
        plt.show()
    
    def generate_detailed_conclusions(self):
        """Generate detailed conclusions about flight delay patterns"""
        print("\n" + "="*70)
        print("DETAILED FLIGHT DELAY PATTERN ANALYSIS & CONCLUSIONS")
        print("="*70)
        
        total_flights = self.df.count()
        
        # 1. Overall Delay Patterns
        print("\n1. OVERALL DELAY PATTERNS:")
        delay_stats = self.df.agg(
            avg(self.target_column).alias("mean"),
            percentile_approx(self.target_column, 0.5).alias("median"),
            percentile_approx(self.target_column, 0.75).alias("q75"),
            percentile_approx(self.target_column, 0.95).alias("p95"),
            min(self.target_column).alias("min"),
            max(self.target_column).alias("max")
        ).collect()[0]
        
        # Check if ARR_DELAY column exists
        arr_delay_col = "ARR_DELAY" if "ARR_DELAY" in [f.name for f in self.df.schema.fields] else self.target_column
        on_time_rate = self.df.filter(col(arr_delay_col) <= 0).count() / total_flights * 100
        delayed_flights = self.df.filter(col(self.target_column) > 15).count() / total_flights * 100
        
        print(f"   • Average total delay: {delay_stats['mean']:.2f} minutes")
        print(f"   • Median delay: {delay_stats['median']:.2f} minutes")
        print(f"   • 75th percentile delay: {delay_stats['q75']:.2f} minutes")
        print(f"   • 95th percentile delay: {delay_stats['p95']:.2f} minutes")
        print(f"   • On-time arrival rate: {on_time_rate:.2f}%")
        print(f"   • Flights delayed >15 min: {delayed_flights:.2f}%")
        
        # 2. Carrier Performance Analysis
        print("\n2. CARRIER PERFORMANCE ANALYSIS:")
        # Use arr_delay_col if available, otherwise use target_column for on-time calculation
        on_time_col = arr_delay_col if "ARR_DELAY" in [f.name for f in self.df.schema.fields] else self.target_column
        carrier_stats = self.df.groupBy("Carrier_Name").agg(
            count("*").alias("flight_count"),
            avg(self.target_column).alias("avg_delay"),
            percentile_approx(self.target_column, 0.5).alias("median_delay"),
            (count(when(col(on_time_col) <= 0, 1)) / count("*") * 100).alias("on_time_pct")
        ).orderBy("avg_delay")
        
        carrier_data = carrier_stats.collect()
        print("   Carrier Performance (sorted by average delay):")
        for carrier in carrier_data:
            print(f"   • {carrier['Carrier_Name']:30s}: Avg={carrier['avg_delay']:6.2f} min, "
                  f"Median={carrier['median_delay']:6.2f} min, On-time={carrier['on_time_pct']:5.2f}%, "
                  f"Flights={carrier['flight_count']:,}")
        
        best_carrier = carrier_data[0]
        worst_carrier = carrier_data[-1]
        
        print(f"\n   Key Insights:")
        print(f"   • Best performing: {best_carrier['Carrier_Name']} "
              f"({best_carrier['avg_delay']:.2f} min avg delay, {best_carrier['on_time_pct']:.1f}% on-time)")
        print(f"   • Worst performing: {worst_carrier['Carrier_Name']} "
              f"({worst_carrier['avg_delay']:.2f} min avg delay, {worst_carrier['on_time_pct']:.1f}% on-time)")
        print(f"   • Performance gap: {worst_carrier['avg_delay'] - best_carrier['avg_delay']:.2f} minutes")
        
        # 3. Temporal Patterns
        print("\n3. TEMPORAL PATTERNS:")
        if 'DAY_OF_WEEK' in [f.name for f in self.df.schema.fields]:
            day_stats = self.df.groupBy("DAY_OF_WEEK").agg(
                count("*").alias("flight_count"),
                avg(self.target_column).alias("avg_delay"),
                percentile_approx(self.target_column, 0.75).alias("q75_delay")
            ).orderBy("DAY_OF_WEEK")
            
            day_data = day_stats.collect()
            day_names = {1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday",
                        5: "Friday", 6: "Saturday", 7: "Sunday"}
            
            print("   Delay by Day of Week:")
            for day in day_data:
                day_name = day_names.get(day['DAY_OF_WEEK'], f"Day {day['DAY_OF_WEEK']}")
                print(f"   • {day_name:12s}: Avg={day['avg_delay']:6.2f} min, "
                      f"Q75={day['q75_delay']:6.2f} min, Flights={day['flight_count']:,}")
            
            worst_day = max(day_data, key=lambda x: x['avg_delay'])
            best_day = min(day_data, key=lambda x: x['avg_delay'])
            print(f"\n   Key Insights:")
            print(f"   • Worst day: {day_names.get(worst_day['DAY_OF_WEEK'])} "
                  f"({worst_day['avg_delay']:.2f} min avg delay)")
            print(f"   • Best day: {day_names.get(best_day['DAY_OF_WEEK'])} "
                  f"({best_day['avg_delay']:.2f} min avg delay)")
        
        # 4. Route Analysis
        print("\n4. ROUTE ANALYSIS:")
        if 'Origin_City' in [f.name for f in self.df.schema.fields] and 'Dest_City' in [f.name for f in self.df.schema.fields]:
            route_stats = self.df.groupBy("Origin_City", "Dest_City").agg(
                count("*").alias("flight_count"),
                avg(self.target_column).alias("avg_delay")
            ).orderBy(col("flight_count").desc()).limit(10)
            
            route_data = route_stats.collect()
            print("   Top 10 Busiest Routes:")
            for route in route_data:
                origin_short = route['Origin_City'].split(',')[0]
                dest_short = route['Dest_City'].split(',')[0]
                print(f"   • {origin_short:20s} -> {dest_short:20s}: "
                      f"Avg delay={route['avg_delay']:6.2f} min, Flights={route['flight_count']:,}")
        
        # 5. Key Conclusions
        print("\n" + "="*70)
        print("KEY CONCLUSIONS & RECOMMENDATIONS")
        print("="*70)
        
        print("\n1. DELAY PREVALENCE:")
        print(f"   • {100 - on_time_rate:.1f}% of flights experience some delay")
        print(f"   • {delayed_flights:.1f}% of flights are significantly delayed (>15 minutes)")
        print(f"   • The median delay is {delay_stats['median']:.1f} minutes, indicating most delays are moderate")
        
        print("\n2. CARRIER VARIABILITY:")
        print(f"   • Significant performance differences exist between carriers")
        print(f"   • Performance gap of {worst_carrier['avg_delay'] - best_carrier['avg_delay']:.1f} minutes between best and worst")
        print(f"   • {best_carrier['Carrier_Name']} demonstrates best on-time performance")
        print(f"   • {worst_carrier['Carrier_Name']} requires operational improvements")
        
        print("\n3. TEMPORAL FACTORS:")
        if 'DAY_OF_WEEK' in [f.name for f in self.df.schema.fields]:
            print(f"   • Day of week significantly impacts delay patterns")
            print(f"   • Weekend travel may have different delay characteristics")
        
        print("\n4. RECOMMENDATIONS:")
        print("   • Implement carrier-specific delay reduction programs")
        print("   • Focus on improving operations during high-delay days")
        print("   • Enhance route-specific delay management")
        print("   • Develop predictive models using selected features for proactive delay management")
        print("   • Monitor and address primary delay causes systematically")
        
        print("\n" + "="*70)
    
    def generate_summary_report(self):
        """Generate comprehensive summary report"""
        print("\n" + "="*60)
        print("SPARK FEATURE SELECTION & EDA SUMMARY REPORT")
        print("="*60)
        
        total_flights = self.df.count()
        
        print(f"\n1. DATASET OVERVIEW:")
        print(f"   • Total flights analyzed: {total_flights:,}")
        print(f"   • Selected features: {len(self.selected_features)}")
        print(f"   • Feature list: {', '.join(self.selected_features[:10])}...")
        
        # Delay statistics
        delay_stats = self.df.agg(
            avg(self.target_column).alias("mean"),
            percentile_approx(self.target_column, 0.95).alias("p95")
        ).collect()[0]
        
        print(f"\n2. DELAY STATISTICS:")
        print(f"   • Average total delay: {delay_stats['mean']:.1f} minutes")
        print(f"   • 95th percentile delay: {delay_stats['p95']:.1f} minutes")
        
        # Best and worst carriers
        carrier_perf = self.df.groupBy("Carrier_Name").agg(
            avg(self.target_column).alias("avg_delay")
        ).orderBy("avg_delay")
        
        best_carrier = carrier_perf.first()
        worst_carrier = carrier_perf.orderBy(col("avg_delay").desc()).first()
        
        print(f"   • Best performing carrier: {best_carrier['Carrier_Name']} ({best_carrier['avg_delay']:.1f} min)")
        print(f"   • Worst performing carrier: {worst_carrier['Carrier_Name']} ({worst_carrier['avg_delay']:.1f} min)")
        
        print(f"\n3. FEATURE SELECTION INSIGHTS:")
        print(f"   • {len(self.selected_features)} features selected from initial dataset")
        print(f"   • Features selected based on variance and correlation with target")
        print(f"   • These features are most relevant for predicting flight delays")
        
        print("\n" + "="*60)

def main():
    """Main function to execute preprocessing, feature selection, and EDA"""
    print("Spark Flight Delay Feature Selection and EDA")
    print("="*60)
    
    # Initialize processor
    file_path = "T_ONTIME_MARKETING.csv"
    sample_size = 100000  # Adjust based on available memory
    
    processor = SparkFlightDataProcessor(file_path, sample_size=sample_size)
    
    # Create Spark session
    processor.create_spark_session()
    
    # Load and preprocess data
    if not processor.load_data():
        return
    
    # Perform preprocessing
    processed_df = processor.preprocess_data()
    
    if processed_df is None:
        return
    
    # Feature Selection
    print("\n" + "="*60)
    print("FEATURE SELECTION")
    print("="*60)
    
    feature_selector = FeatureSelector(processed_df, target_column="TotalDelay")
    selected_features = feature_selector.select_features(
        method="combined",
        variance_threshold=0.001,  # Lower threshold for variance
        correlation_threshold=0.001  # Lower threshold for correlation
    )
    
    # Get DataFrame with selected features
    selected_df = feature_selector.get_selected_dataframe()
    
    # Save preprocessed data with selected features
    # Convert to Pandas for easier saving (sample if too large)
    print("\nSaving preprocessed data...")
    row_count = selected_df.count()
    if row_count > 50000:
        print(f"Dataset has {row_count:,} rows, sampling 50,000 for CSV output...")
        df_to_save = selected_df.sample(False, 50000 / row_count).toPandas()
    else:
        df_to_save = selected_df.toPandas()
    
    output_file = "flight_data_spark_preprocessed.csv"
    df_to_save.to_csv(output_file, index=False)
    print(f"Preprocessed data with selected features saved to: {output_file}")
    print(f"Saved {len(df_to_save):,} rows with {len(df_to_save.columns)} columns")
    
    # EDA
    print("\n" + "="*60)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*60)
    
    eda = SparkEDA(selected_df, selected_features, target_column="TotalDelay")
    
    # Perform EDA
    eda.basic_statistics()
    eda.analyze_by_carrier()
    eda.analyze_by_day_of_week()
    eda.create_visualizations(sample_size=50000)
    eda.generate_detailed_conclusions()
    eda.generate_summary_report()
    
    print(f"\n=== Analysis Complete ===")
    print(f"Generated files:")
    print(f"• {output_file} - Preprocessed data with selected features")
    print(f"• spark_feature_selection_eda.png - EDA visualizations")
    
    # Stop Spark session
    processor.spark.stop()

if __name__ == "__main__":
    main()
