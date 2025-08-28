import pandas as pd

TRAIN_PATH = "/local/data/train_dataset_sorted.csv"
VAL_PATH = "/local/data/val_dataset_sorted.csv"
TEST_PATH = "/local/data/test_dataset_sorted.csv"

SELECTED_FEATURES = [
   'Init Fwd Win Byts', 'Dst Port', 'Fwd Seg Size Min', 'TotLen Fwd Pkts',
       'Fwd Header Len', 'Subflow Fwd Byts', 'Fwd Pkt Len Mean', 'Fwd IAT Tot',
       'Flow Pkts/s', 'Fwd IAT Max', 'Flow Duration', 'Flow IAT Max',
       'Flow IAT Mean', 'Fwd Pkts/s', 'Fwd Seg Size Avg', 'Fwd IAT Min',
       'Fwd IAT Std', 'Flow IAT Min', 'Init Bwd Win Byts', 'Fwd Pkt Len Max']


def load_dataset(path):
    return pd.read_csv(path)

def process_dataframe(df, selected_features=SELECTED_FEATURES):
    X = df[selected_features]
    y = df['Label'].apply(lambda x: 0 if x == 0 else 1)
    return X, y


def load_and_process_all():
    train_df = load_dataset(TRAIN_PATH)
    val_df = load_dataset(VAL_PATH)
    test_df = load_dataset(TEST_PATH)

    X_train, y_train = process_dataframe(train_df)
    X_val, y_val = process_dataframe(val_df)
    X_test, y_test = process_dataframe(test_df)

    return X_train, y_train, X_val, y_val, X_test, y_test


