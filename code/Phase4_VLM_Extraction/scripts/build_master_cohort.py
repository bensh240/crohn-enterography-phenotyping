import sqlite3
import pandas as pd

DB_PATH = "/path/to/registry_db/epirn_reports_v3a.db"

def build_cohort():
    print("🔄 Loading data from Database...")
    conn = sqlite3.connect(DB_PATH)
    
    # 1. Load the scans (dicoms) and add patient_id from the reports table
    query = """
    SELECT d.accession_number, d.modality, r.patient_id 
    FROM dicoms d
    LEFT JOIN reports r ON d.accession_number = r.accession_number
    WHERE d.modality = 'MR'
    """
    df_base = pd.read_sql_query(query, conn)
    df_base = df_base.drop_duplicates(subset=['accession_number'])
    print(f"📷 Found {len(df_base)} unique MRI scans with Patient IDs.")

    # 2. Load the labels (findings)
    df_preds = pd.read_sql_query("SELECT * FROM all_preds", conn)
    
    # 3. Load the outcomes
    df_outcomes = pd.read_sql_query("SELECT accession_number, event_surgury, duration_surgury, event_bio, duration_bio FROM outcomes", conn)

    conn.close()

    print("\n🔗 Merging tables...")
    # Join the MRI scans to the labels
    master_df = pd.merge(df_base, df_preds, on='accession_number', how='inner')
    
    # Join the outcomes
    master_df = pd.merge(master_df, df_outcomes, on='accession_number', how='left')

    # Convert the labels to clean numbers and derive disease status
    disease_cols = [col for col in master_df.columns if col.endswith('_0_1')]
    for col in disease_cols:
        master_df[col] = pd.to_numeric(master_df[col], errors='coerce').fillna(0)
        
    master_df['has_disease'] = master_df[disease_cols].sum(axis=1) > 0

    # Save the master table as CSV
    out_path = "data/master_cohort_v16.csv"
    master_df.to_csv(out_path, index=False)
    print(f"💾 Saved master dataset (WITH Patient IDs) to: {out_path}\n")

if __name__ == "__main__":
    build_cohort()