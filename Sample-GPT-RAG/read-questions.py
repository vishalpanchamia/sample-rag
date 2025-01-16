import pandas as pd

def process_questions_and_answers(file_path: str, sheet_name: str = 'Sheet1', output_path: str = None):
    """
    Reads an Excel file with questions and answers, appends the answer to each question,
    and writes the result back to the file or to a specified output file.

    Args:
        file_path (str): Path to the input Excel file.
        sheet_name (str): Name of the sheet to read. Defaults to 'Sheet1'.
        output_path (str): Path to save the modified file. Defaults to overwriting the input file.
    """
    try:
        # Read the Excel file
        df = pd.read_excel(file_path, sheet_name=sheet_name)

        # Check if the required columns are present
        if 'Questions' not in df.columns or 'Answers' not in df.columns:
            raise ValueError("The Excel file must contain 'Questions' and 'Answers' columns.")

        # Process each question by appending the answer
        df['Questions'] = df.apply(lambda row: f"{row['Questions']} ans: {row['Answers']}", axis=1)

        # Optionally, remove the 'Answers' column if it's no longer needed
        df.drop(columns=['Answers'], inplace=True)

        # Save the updated data back to the Excel file
        output_path = output_path or file_path
        df.to_excel(output_path, index=False, sheet_name=sheet_name)
        print(f"Processed file saved at: {output_path}")

    except Exception as e:
        print(f"Error: {e}")

# Example usage
input_file = "questions_and_answers.xlsx"  # Replace with your Excel file path
process_questions_and_answers(input_file)
