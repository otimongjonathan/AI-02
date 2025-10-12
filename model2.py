import pandas as pd
import numpy as np
from pathlib import Path
from prophet import Prophet
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

def load_and_prepare_data(csv_path: Path):
    """Load and prepare the agricultural data"""
    try:
        df = pd.read_csv(csv_path)
        df['date'] = pd.to_datetime(df['date'])
        
        numeric_cols = ["Seed", "Fertilizer", "Pesticide", "Herbicide", "Labor"]
        df['total_cost'] = df[numeric_cols].sum(axis=1)
        
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def get_user_input():
    """Get user input for forecasting"""
    print("=" * 60)
    print("AGRICULTURAL INPUT COST FORECASTING SYSTEM")
    print("Prophet Time Series Model")
    print("=" * 60)
    
    regions = ["Central", "Eastern", "Northern", "Western"]
    crops = ["Beans", "Cassava", "Maize", "Rice"]
    
    print("Available regions:", ", ".join(regions))
    print("Available crops:", ", ".join(crops))
    print()
    
    while True:
        region = input("Enter region: ").strip().title()
        if region in regions:
            break
        print(f"Invalid region. Choose from: {', '.join(regions)}")
    
    while True:
        crop = input("Enter crop: ").strip().title()
        if crop in crops:
            break
        print(f"Invalid crop. Choose from: {', '.join(crops)}")
    
    while True:
        try:
            months_ahead = int(input("How many months ahead to forecast? (1-24): "))
            if 1 <= months_ahead <= 24:
                break
            print("Please enter between 1 and 24 months")
        except ValueError:
            print("Please enter a valid number")
    
    return region, crop, months_ahead

def train_prophet_model(data, region, crop):
    """Train Prophet model on the data"""
    try:
        filtered_data = data[(data['region'] == region) & (data['crop'] == crop)].copy()
        
        if len(filtered_data) < 10:
            raise ValueError(f"Insufficient data for {region} - {crop}. Need at least 10 data points.")
        
        # Prepare data for Prophet
        ts_data = filtered_data[['date', 'total_cost']].copy()
        ts_data.columns = ['ds', 'y']
        ts_data = ts_data.sort_values('ds')
        
        # Create and fit model with enhanced configuration
        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            changepoint_prior_scale=0.05,
            seasonality_prior_scale=10.0,
            holidays_prior_scale=10.0,
            seasonality_mode='multiplicative'
        )
        
        # Add custom seasonality
        model.add_seasonality(name='quarterly', period=91.25, fourier_order=5)
        model.add_seasonality(name='biannual', period=182.5, fourier_order=3)
        
        model.fit(ts_data)
        return model, ts_data
        
    except Exception as e:
        print(f"Error training Prophet model: {e}")
        return None, None

def make_predictions(model, months_ahead):
    """Generate predictions using Prophet"""
    try:
        future = model.make_future_dataframe(periods=months_ahead, freq='M')
        forecast = model.predict(future)
        
        # Get only future predictions
        last_historical_date = forecast['ds'].max() - timedelta(days=30*months_ahead)
        future_forecast = forecast[forecast['ds'] > last_historical_date]
        
        return future_forecast
    except Exception as e:
        print(f"Error making predictions: {e}")
        return None

def display_results(forecast, region, crop, months_ahead):
    """Display forecast results"""
    print("\n" + "=" * 60)
    print(f"FORECAST RESULTS FOR {region.upper()} - {crop.upper()}")
    print(f"Forecasting {months_ahead} months ahead from {datetime.now().strftime('%Y-%m-%d')}")
    print("=" * 60)
    
    for _, row in forecast.iterrows():
        date_str = row['ds'].strftime('%Y-%m')
        prediction = row['yhat']
        lower = row['yhat_lower']
        upper = row['yhat_upper']
        
        print(f"{date_str}: UGX {prediction:,.0f} (range: UGX {lower:,.0f} - UGX {upper:,.0f})")
    
    # Summary statistics
    avg_cost = forecast['yhat'].mean()
    min_cost = forecast['yhat'].min()
    max_cost = forecast['yhat'].max()
    min_date = forecast.loc[forecast['yhat'].idxmin(), 'ds'].strftime('%Y-%m')
    max_date = forecast.loc[forecast['yhat'].idxmax(), 'ds'].strftime('%Y-%m')
    
    print(f"\nSUMMARY STATISTICS:")
    print(f"Average predicted cost: UGX {avg_cost:,.0f}")
    print(f"Lowest predicted cost:  UGX {min_cost:,.0f} in {min_date}")
    print(f"Highest predicted cost: UGX {max_cost:,.0f} in {max_date}")
    
    print(f"\nBUDGET PLANNING RECOMMENDATIONS:")
    print(f"Consider purchasing in {min_date} for lowest costs")
    print(f"Avoid purchasing in {max_date} - highest predicted costs")
    print(f"Budget range: UGX {min_cost:,.0f} - UGX {max_cost:,.0f}")
    
    # Additional insights
    cost_range = max_cost - min_cost
    if cost_range > avg_cost * 0.2:
        print(f"\n📊 SIGNIFICANT COST VARIATION DETECTED:")
        print(f"Costs vary by UGX {cost_range:,.0f} ({cost_range/avg_cost*100:.1f}% of average)")
        print("Consider flexible purchasing strategy to capitalize on low-cost periods")

def create_forecast_plot(model, forecast, region, crop):
    """Create and save forecast visualization"""
    try:
        fig = model.plot(forecast, figsize=(14, 8))
        plt.title(f'Agricultural Input Cost Forecast: {region} - {crop}', 
                 fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Total Input Cost (UGX)', fontsize=12)
        plt.grid(True, alpha=0.3)
        
        # Add annotations for min and max points
        min_idx = forecast['yhat'].idxmin()
        max_idx = forecast['yhat'].idxmax()
        
        plt.annotate(f'LOWEST: UGX {forecast.loc[min_idx, "yhat"]:,.0f}', 
                    xy=(forecast.loc[min_idx, 'ds'], forecast.loc[min_idx, 'yhat']),
                    xytext=(15, 30), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='green', alpha=0.8),
                    arrowprops=dict(arrowstyle='->', color='green', lw=1.5),
                    fontweight='bold')
        
        plt.annotate(f'HIGHEST: UGX {forecast.loc[max_idx, "yhat"]:,.0f}', 
                    xy=(forecast.loc[max_idx, 'ds'], forecast.loc[max_idx, 'yhat']),
                    xytext=(15, -40), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='red', alpha=0.8),
                    arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                    fontweight='bold')
        
        plt.tight_layout()
        
        filename = f"forecast_{region}_{crop}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"📊 Forecast chart saved as: {filename}")
        return True
        
    except Exception as e:
        print(f"Error creating plot: {e}")
        return False

def main():
    """Main function to run the forecasting system"""
    try:
        # Check if data file exists
        data_path = Path("pivot_input_prices_wide.csv")
        if not data_path.exists():
            print("❌ ERROR: Data file 'pivot_input_prices_wide.csv' not found!")
            print("Please ensure the file is in the current directory.")
            return
        
        print("📁 Loading agricultural input price data...")
        data = load_and_prepare_data(data_path)
        if data is None:
            return
        
        print(f"✅ Successfully loaded {len(data)} records")
        
        # Get user input
        region, crop, months_ahead = get_user_input()
        
        print(f"\n🚀 Training Prophet model for {region} - {crop}...")
        model, historical_data = train_prophet_model(data, region, crop)
        if model is None:
            return
        
        print(f"✅ Model trained on {len(historical_data)} historical data points")
        
        # Make predictions
        print(f"📈 Generating {months_ahead}-month forecast...")
        forecast = make_predictions(model, months_ahead)
        if forecast is None:
            return
        
        # Display results
        display_results(forecast, region, crop, months_ahead)
        
        # Create visualization
        print(f"\n🎨 Creating forecast visualization...")
        create_forecast_plot(model, forecast, region, crop)
        
        # Save results
        results_filename = f"forecast_results_{region}_{crop}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].to_csv(results_filename, index=False)
        print(f"💾 Detailed results saved as: {results_filename}")
        
        print(f"\n✅ FORECASTING COMPLETE!")
        print("Check the generated files for detailed analysis and visualizations.")
        
    except Exception as e:
        print(f"❌ Error occurred: {e}")
        print("Please check your data and try again later.")

if __name__ == "__main__":
    main()