import pandas as pd

# 1. Please enter the exact filenames of your 3 CSV files here.
# e.g.: ['users.csv', 'listen_events.csv', 'track_features.csv']
filenames = ['data/context_content_features.csv', 'data/sentiment_values.csv', 'data/user_track_hashtag_timestamp.csv']

# 2. Check each file in order.
for file in filenames:
    print(f"\n=============================================")
    print(f"📄 Starting check for file: {file}")
    print(f"=============================================")
    
    try:
        # 3. Key! Use nrows=100 to read only 100 lines, not the whole file.
        #    This allows checking the structure of huge files in 1 sec without memory issues!
        df_sample = pd.read_csv(file, nrows=100)
        
        # 4. (Result 1) Print the top 5 rows to see what the data looks like.
        print(f"\n--- [ {file} ] Top 5 Rows Data Example ---")
        print(df_sample.head())
        
        # 5. (Result 2) Use .info() to see a summary of the column information.
        #    This is key for understanding the data!
        print(f"\n--- [ {file} ] Column Info Summary ---")
        # .info() is called separately as putting it in print() also outputs None
        df_sample.info()
        
    except FileNotFoundError:
        print(f"\n*** [ {file} ] File not found. Please check the filename. ***")
    except Exception as e:
        print(f"\n*** [ {file} ] Error reading file: {e} ***")

print("\n\n✅ All file checks are complete.")