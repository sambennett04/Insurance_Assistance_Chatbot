
import pandas as pd
import json

def convert_csv_to_jsonl(csv_path, output_path, system_message):
    # Load the CSV file
    df = pd.read_csv(csv_path)

    # Construct the JSONL structure
    converted_data = []
    for _, row in df.iterrows():
        json_obj = {
            "messages": [
                system_message,
                {"role": "user", "content": row["instruction"]},
                {"role": "assistant", "content": row["response"]}
            ]
        }
        converted_data.append(json_obj)

    # Write to JSONL
    with open(output_path, 'w', encoding='utf-8') as f:
        for entry in converted_data:
            json.dump(entry, f)
            f.write('\n')

if __name__ == "__main__":
    # Define input and output paths
    csv_path = "bitext-insurance-llm-chatbot-training-dataset.csv"
    output_path = "converted_bitext_insurance_dataset.jsonl"
    
    # Define system message
    system_message = {
        "role": "system",
        "content": "You are a chatbot that answers questions about an insurance policy for a user."
    }

    convert_csv_to_jsonl(csv_path, output_path, system_message)
