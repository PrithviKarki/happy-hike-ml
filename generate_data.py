import pandas as pd
import numpy as np

def create_custom_dataset():
    np.random.seed(42)
    n_samples = 500
    
    # 1. Generate core features
    length = np.random.uniform(1, 15, n_samples)  # miles
    elev_gain = length * np.random.uniform(100, 500, n_samples)  # feet
    popularity = np.random.randint(50, 5000, n_samples)  # number of reviews
    
    # 2. Logic-based Difficulty Labeling (The "Ground Truth")
    difficulty = []
    for l, e in zip(length, elev_gain):
        if l < 4 and e < 800:
            difficulty.append("Easy")
        elif l > 8 or e > 2500:
            difficulty.append("Hard")
        else:
            difficulty.append("Moderate")
            
    df = pd.DataFrame({
        'Trail_name': [f"Trail_{i}" for i in range(n_samples)],
        'Length': length,
        'Elevation_Gain': elev_gain,
        'Popularity': popularity,
        'Difficulty': difficulty
    })
    
    df.to_csv('data/Custom_Trails.csv', index=False)
    print("Custom dataset created at data/Custom_Trails.csv")

if __name__ == "__main__":
    create_custom_dataset()