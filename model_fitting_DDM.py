#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb 25 18:21:18 2026

@author: benwagner
"""


#%% --- 0. CONTROL PANEL: SELECT GROUP AND DAY ---
data_group = "AUD"  # Change to "AUD" or CONTROL
target_day = 1          # Change to 2 for Day 2 data

#%%
import os
import pandas as pd
import numpy as np

# Change working directory -> change to your directory where the data is
home = os.path.expanduser("~")
path = os.path.join(home,"actionsequence_aud") # replace with your own path to the repository
os.chdir(path)
print(f"Current Working Directory: {os.getcwd()}")

# 1. Load Data Based on Group Selection ---
if data_group == "CONTROL":
    # Make sure this matches your actual filenames, I also upload the new datasets
    this_dataset = "data_for_HSSM_HC_qdiff_july.csv" 
elif data_group == "AUD":
    this_dataset = "data_for_HSSM_AUD_qdiff_july.csv"
else:
    raise ValueError("data_group must be either 'CONTROL' or 'AUD'")

print(f"Loading dataset: {this_dataset}...")
df = pd.read_csv(this_dataset)

# Filter by Day ---
initial_total_trials = len(df)
df = df[df['day'] == target_day].copy()
print(f"Filtered to {data_group} - Day {target_day}. Retained {len(df)} out of {initial_total_trials} total trials.")


#%%
# Define model
import numpyro
#numpyro.set_host_device_count(20) 

import hssm
import arviz as az

# RT Filtering (Now only applies to the selected group and day)
initial_count = len(df)
df['rt'] = df['rt'] / 1000.0 if df['rt'].max() > 100 else df['rt']
df = df[df['rt'] >= 0.150].copy()
removed = initial_count - len(df)
print(f"Removed {removed} trials as fast guesses (RT < 150ms).")

#%%
# --- 3. Clean Data Vectors ---
rt_clean = df['rt'] / 1000.0 if df['rt'].max() > 100 else df['rt']
resp_clean = df['choices_GD'].astype(int).replace(0, -1)

condition_map = {1: 'congruent', 2: 'incongruent', 3: 'random'}
joker_clean = df['jokercond'].map(condition_map)
loop_clean = "sub_" + df['loopID'].astype(str)

# --- 4. Construct Clean DataFrame ---
df_slim = pd.DataFrame({
    'rt': rt_clean,
    'response': resp_clean,
    'joker_label': joker_clean,
    #'qdiff': df['qdiff'],
    #'repdiff': df['repdiff'],
    'loopID': loop_clean
})

# Drop NaNs BEFORE subsetting
df_slim = df_slim.dropna()

# --- 5. SUBSET TO PARTICIPANTS ---
# (Adjust this slice depending on which batch you are running)
next_30_ids = df_slim['loopID'].unique()[0:10]
df_subset = df_slim[df_slim['loopID'].isin(next_30_ids)].copy()

#Completely reset the index to remove gaps!
df_subset = df_subset.reset_index(drop=True)

# --- 6. Set Baseline properly ---
df_subset['joker_label'] = pd.Categorical(
    df_subset['joker_label'], 
    categories=['random', 'congruent', 'incongruent'], 
    ordered=False
)

print(f"Clean SUBSET dataframe created for {data_group} Day {target_day}. Shape: {df_subset.shape}")
print(f"Ready to fit model...")

#%%
import warnings
import pickle
from datetime import datetime
import pandas as pd
import bambi as bmb
import arviz as az
import hssm

# Suppress all warnings
warnings.filterwarnings("ignore")

results_df = pd.DataFrame()

#maybe increase to n_tune = 8000 and keep n_draws = 3000  #if some subs don´t converge
n_draws = 3000
n_tune = 5000

# Loop through each unique participant ID
for i in df_subset['loopID'].unique():
    print(f"\n\n===== Doing subject {i} ======")
    df_individual = df_subset[df_subset['loopID'] == i]
    
    # Define the non-hierarchical model for the individual
    model_individual = hssm.HSSM(
        data=df_individual,
        model="angle",
        #p_outlier={"name": "Uniform", "lower": 0.0001, "upper": 0.5},
        #lapse=bmb.Prior("Uniform", lower=0.0, upper=20.0),
        include=[
            {
                "name": "v",
                "prior": {
                    "Intercept": {
                        "name": "Uniform", 
                        "lower": -4.0, 
                        "upper": 4.0, 
                        "initval": 2.0
                    },
                    "C(joker_label, Treatment('random'))": {
                        "name": "Normal", "mu": 0.0, "sigma": 0.5
                    }
                },
                "formula": "v ~ 1 + C(joker_label, Treatment('random'))",
                "link": "identity", 
            }, 
            {
                "name": "z",
                "prior": { 
                    "Intercept": {
                        "name": "Uniform", 
                        "lower": 0.1, 
                        "upper": 0.9, 
                        "initval": 0.5
                    },
                    "C(joker_label, Treatment('random'))": {
                        "name": "Normal", "mu": 0.0, "sigma": 0.1
                    }
                },
                "formula": "z ~ 1 + C(joker_label, Treatment('random'))",
                "link": "identity", 
            }
        ],
    )

    try:
        infer_data_indiv = model_individual.sample(
            sampler="nuts_numpyro", 
            chains=3, 
            cores=3, 
            draws=n_draws, 
            tune=n_tune,
            target_accept=0.95, 
            nuts_kwargs={"max_tree_depth": 15}, 
            progress_bar=True 
        )
    except ValueError as e:
        print(f"Bypassing crash for {i}: {e}")
        infer_data_indiv = model_individual._inference_obj
    
    # Grab summary (ignoring convergence warnings for this test)
    summary_indiv = az.summary(infer_data_indiv)
        
    # Extract main parameters and append to our master dataframe
    summary_df = summary_indiv.iloc[0:13, :].copy()
    summary_df['ag_idx'] = i
    summary_df['num_samples'] = n_draws + n_tune
    results_df = pd.concat((results_df, summary_df))
    print(f"Subject {i} finished and saved to active dataframe.")

# Save the final compiled dataframe
timestamp = datetime.now().strftime("%Y-%m-%d_%H_%M_%S")
pickle_name = f"angle_lapses_{data_group}_{target_day}_{timestamp}.p"

with open(pickle_name, "wb") as f:
    pickle.dump(results_df, f)
    
print(f"All subjects complete. Fast test finished. Results saved to {pickle_name}.")




 #%%

import pandas as pd

# 1. Load the results file 
# (Make sure to replace the filename with the exact timestamped file you generated)
file_name = "angle_lapses_individual_loop_2026-02-28_22_46_19.p"
results_df = pd.read_pickle(file_name)

# 2. Select the subject you want to check
target_subject = "sub_1"  # Change this to whichever ID you want to inspect
sub_data = results_df[results_df['ag_idx'] == target_subject]

# 3. Filter down to the most important columns
# We want the estimate (mean), the 94% Credible Interval (hdi), and the diagnostics
key_columns = ['mean', 'sd', 'hdi_3%', 'hdi_97%', 'r_hat', 'ess_bulk']
print(f"===== Parameter Estimates for {target_subject} =====")
print(sub_data[key_columns])

# 4. Automated Convergence Check
# We check if any R-hat crossed the 1.05 threshold
bad_parameters = sub_data[sub_data['r_hat'] > 1.05]

print("\n===== Convergence Report =====")
if bad_parameters.empty:
    print(f"✅ PERFECT: All parameters for {target_subject} converged safely.")
else:
    print(f"⚠️ WARNING: The following parameters struggled to converge:")
    print(bad_parameters[['r_hat', 'ess_bulk']])
