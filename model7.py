import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings('ignore')

class SimpleCropAdvisor:
    def __init__(self):
        # Load your dataset
        self.df = pd.read_csv('uganda_agri_input_prices_2020_2024__head__clean.csv')
        self.preprocess_data()
        self.scalers = {}
        self.models = {}
        
    def preprocess_data(self):
        """Basic data preparation"""
        self.df['date'] = pd.to_datetime(self.df['date'])
        # Calculate total cost per crop per region
        self.crop_costs = self.df.groupby(['crop', 'region'])['price_ugx'].sum().reset_index()
        self.crop_costs.rename(columns={'price_ugx': 'total_cost'}, inplace=True)
        
        # Create time series combinations for LSTM-ARIMA
        self.df['crop_region'] = self.df['crop'] + '_' + self.df['region']
    
    def prepare_lstm_data(self, crop_region, lookback=3):
        """Prepare data for LSTM"""
        subset = self.df[self.df['crop_region'] == crop_region].copy()
        
        if len(subset) < lookback + 1:
            return None, None, None
            
        subset = subset.sort_values('date')
        prices = subset['price_ugx'].values
        
        # Normalize
        scaler = MinMaxScaler()
        prices_scaled = scaler.fit_transform(prices.reshape(-1, 1))
        
        # Create sequences
        X, y = [], []
        for i in range(len(prices_scaled) - lookback):
            X.append(prices_scaled[i:(i + lookback), 0])
            y.append(prices_scaled[i + lookback, 0])
            
        X = np.array(X)
        y = np.array(y)
        X = X.reshape(X.shape[0], X.shape[1], 1)
        
        return X, y, scaler
    
    def build_lstm_model(self):
        """Build simple LSTM model"""
        model = Sequential([
            LSTM(32, return_sequences=True, input_shape=(3, 1)),
            Dropout(0.2),
            LSTM(16, return_sequences=False),
            Dropout(0.2),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        return model
    
    def train_hybrid_models(self):
        """Train both LSTM and ARIMA models"""
        print("🔄 Training hybrid LSTM-ARIMA models...")
        
        for combo in self.df['crop_region'].unique():
            try:
                # LSTM Training
                X, y, scaler = self.prepare_lstm_data(combo)
                if X is not None and len(X) > 0:
                    lstm_model = self.build_lstm_model()
                    lstm_model.fit(X, y, batch_size=1, epochs=20, verbose=0)
                    self.models[f'lstm_{combo}'] = lstm_model
                    self.scalers[f'lstm_{combo}'] = scaler
            
                # ARIMA Training
                subset = self.df[self.df['crop_region'] == combo].sort_values('date')
                if len(subset) >= 3:
                    try:
                        arima_model = ARIMA(subset['price_ugx'], order=(1, 1, 1))
                        arima_fit = arima_model.fit()
                        self.models[f'arima_{combo}'] = arima_fit
                    except:
                        pass
            except:
                pass
        
        print(" Hybrid models ready!")
    
    def predict_future_trend(self, crop, region):
        """Use hybrid LSTM-ARIMA to predict price trend"""
        combo = f"{crop}_{region}"
        
        predictions = {}
        
        # LSTM Prediction
        lstm_key = f'lstm_{combo}'
        if lstm_key in self.models:
            X, _, scaler = self.prepare_lstm_data(combo)
            if X is not None:
                last_sequence = X[-1].reshape(1, X.shape[1], 1)
                lstm_pred_scaled = self.models[lstm_key].predict(last_sequence, verbose=0)
                lstm_pred = scaler.inverse_transform(lstm_pred_scaled.reshape(-1, 1))[0][0]
                predictions['lstm'] = lstm_pred
        
        # ARIMA Prediction
        arima_key = f'arima_{combo}'
        if arima_key in self.models:
            try:
                arima_forecast = self.models[arima_key].forecast(steps=1)
                predictions['arima'] = arima_forecast.iloc[0]
            except:
                pass
        
        # Hybrid prediction
        if len(predictions) >= 2:
            hybrid_pred = np.mean(list(predictions.values()))
            trend = "UP" if hybrid_pred > 0 else "DOWN"
            return f"Price trend: {trend} (Hybrid LSTM-ARIMA)"
        elif predictions:
            trend = "UP" if list(predictions.values())[0] > 0 else "DOWN"
            return f"Price trend: {trend} (Single model)"
        else:
            return "Price trend: Stable (No prediction)"
    
    def calculate_profitability(self, crop, region, land_size, capital):
        """Calculate if this crop makes sense with trend analysis"""
        # Get crop cost
        cost_data = self.crop_costs[
            (self.crop_costs['crop'] == crop) & 
            (self.crop_costs['region'] == region)
        ]
        
        if cost_data.empty:
            return None
            
        cost_per_ha = cost_data['total_cost'].iloc[0]
        total_cost = cost_per_ha * land_size
        
        # Get trend prediction
        trend_analysis = self.predict_future_trend(crop, region)
        
        # Adjust ROI based on trend
        base_roi = 25  # Base ROI percentage
        if "UP" in trend_analysis:
            base_roi += 5  # Better returns if prices going up
        elif "DOWN" in trend_analysis:
            base_roi -= 10  # Worse returns if prices going down
        
        expected_profit = total_cost * (base_roi / 100)
        roi = base_roi
        
        return {
            'total_cost': total_cost,
            'expected_profit': expected_profit,
            'roi': roi,
            'can_afford': capital >= total_cost,
            'shortfall': total_cost - capital if capital < total_cost else 0,
            'trend_analysis': trend_analysis
        }
    
    def get_recommendation(self, crop, region, land_size, capital):
        """Simple magic → clear recommendation"""
        print(f"\n Analyzing {crop} in {region} with hybrid LSTM-ARIMA...")
        
        # Calculate profitability with trend analysis
        result = self.calculate_profitability(crop, region, land_size, capital)
        
        if not result:
            return "No data for this crop-region combination"
        
        # Find alternatives with their own trend analysis
        alternatives = []
        for alt_crop in ['Maize', 'Beans', 'Rice', 'Cassava']:
            if alt_crop != crop:
                alt_result = self.calculate_profitability(alt_crop, region, land_size, capital)
                if alt_result:
                    alternatives.append({
                        'crop': alt_crop,
                        'roi': alt_result['roi'],
                        'cost': alt_result['total_cost'],
                        'trend': alt_result['trend_analysis']
                    })
        
        # Sort by ROI (best first)
        alternatives.sort(key=lambda x: x['roi'], reverse=True)
        
        # Generate final recommendation
        recommendation = ""
        
        # Add trend analysis
        recommendation += f"{result['trend_analysis']}\n"
        
        if not result['can_afford']:
            recommendation += f" INSUFFICIENT CAPITAL\nNeed: UGX {result['total_cost']:,.0f}\nHave: UGX {capital:,.0f}\nShortfall: UGX {result['shortfall']:,.0f}"
        
        elif result['roi'] > 25:
            best_alt = alternatives[0] if alternatives else None
            if best_alt and best_alt['roi'] > result['roi'] + 5:
                recommendation += f"🟢 GOOD but consider {best_alt['crop']}\nCurrent ROI: {result['roi']:.1f}%\n{best_alt['crop']} ROI: {best_alt['roi']:.1f}%\n{best_alt['trend']}"
            else:
                recommendation += f"✅ EXCELLENT - GO FOR IT!\nROI: {result['roi']:.1f}%\nExpected Profit: UGX {result['expected_profit']:,.0f}"
        
        elif result['roi'] > 10:
            recommendation += f"🟡 MODERATE - PROCEED WITH CAUTION\nROI: {result['roi']:.1f}%\nConsider scaling down land size"
        
        else:
            best_alt = alternatives[0] if alternatives else None
            if best_alt:
                recommendation += f"🔴 SWITCH to {best_alt['crop']}\nCurrent ROI: {result['roi']:.1f}%\n{best_alt['crop']} ROI: {best_alt['roi']:.1f}%\n{best_alt['trend']}"
            else:
                recommendation += f"❌ AVOID - POOR RETURNS\nROI: {result['roi']:.1f}%\nConsider other crops or reduce scale"
        
        return recommendation

# Simple input and output
def main():
    print(" SMART CROP ADVISOR (LSTM-ARIMA Hybrid)")
    print("=" * 50)
    
    # Get inputs
    crop = input("Enter crop (Maize/Beans/Rice/Cassava): ").strip().title()
    region = input("Enter region (Central/Eastern/Northern): ").strip().title()
    land_size = float(input("Enter land size (hectares): "))
    capital = float(input("Enter your capital (UGX): "))
    
    # Do the magic
    advisor = SimpleCropAdvisor()
    advisor.train_hybrid_models()
    
    # Get recommendation
    recommendation = advisor.get_recommendation(crop, region, land_size, capital)
    
    # Show result
    print("\n" + "=" * 50)
    print("🎯 HYBRID RECOMMENDATION (LSTM + ARIMA)")
    print("=" * 50)
    print(recommendation)
    print("=" * 50)

if __name__ == "__main__":
    main()