# ============================================================
# 🚗 EXPORT SCRIPT — Run this in Google Colab AFTER training
# ============================================================
# This script saves your trained model, encoder, and dropdown
# data so the Streamlit app can use them without the full CSV.
#
# INSTRUCTIONS:
# 1. Run all cells in your notebook up to and including the
#    model training cell (Cell 13).
# 2. Paste this code into a NEW cell at the bottom and run it.
# 3. Download the 3 generated .joblib files from Colab's
#    file browser (left sidebar → Files).
# 4. Place them in the same folder as app.py.
# ============================================================

import joblib

# --- 1. Save the trained Linear Regression model ---
joblib.dump(model, 'model.joblib')
print("✅ Saved: model.joblib")

# --- 2. Save the fitted Target Encoder ---
joblib.dump(encoder, 'encoder.joblib')
print("✅ Saved: encoder.joblib")

# --- 3. Save dropdown options for the Streamlit UI ---
# This extracts unique values from df_filtered so the app
# can populate its dropdowns without needing the full CSV.
car_data = {
    'brands': sorted(df_filtered['brand'].unique().tolist()),
    'models': sorted(df_filtered['model'].unique().tolist()),
    'fuel_types': sorted(df_filtered['fuel_type'].unique().tolist()),
    'engines': sorted(df_filtered['engine'].unique().tolist()),
    'transmissions': sorted(df_filtered['transmission'].unique().tolist()),
    'ext_colors': sorted(df_filtered['ext_col'].unique().tolist()),
    'int_colors': sorted(df_filtered['int_col'].unique().tolist()),
}

joblib.dump(car_data, 'car_data.joblib')
print("✅ Saved: car_data.joblib")

print("\n🎉 All 3 files exported! Download them from the Files panel.")
print("   → model.joblib")
print("   → encoder.joblib")
print("   → car_data.joblib")
