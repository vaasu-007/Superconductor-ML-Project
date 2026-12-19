import mysql.connector
import pandas as pd
import numpy as np
import getpass

def fetch_data_from_mysql():
    connection = None
    cursor = None

    try:
        mysql_password = getpass.getpass("Enter your MySQL password: ")

        connection = mysql.connector.connect(
            host="localhost",
            user="root",
            password=mysql_password,
            database="superconductor_db"
        )

        print("Connected to MySQL successfully!")

        cursor = connection.cursor()
        cursor.execute("SELECT * FROM superconductor_data")

        columns = [column[0] for column in cursor.description]
        records = cursor.fetchall()

        df = pd.DataFrame(records, columns=columns)

        print("Dataset retrieved from MySQL!")
        print("Dataset shape:", df.shape)

        return df

    except mysql.connector.Error as error:
        print("MySQL Error:", error)
        return None

    finally:
        if cursor is not None:
            cursor.close()

        if connection is not None and connection.is_connected():
            connection.close()
            print("MySQL connection closed!")


# Retrieve dataset from MySQL
df = fetch_data_from_mysql()

if df is not None:

    # Data preprocessing
    df = df.drop_duplicates()

    X = df.drop("critical_temp", axis=1)
    y = df["critical_temp"]

    print("\nData preprocessing completed!")
    print("Features:", X.shape[1])
    print("Records:", X.shape[0])

    print("\nMachine Learning dataset is ready!")
    print("Use Google Colab for model training because of the Windows sklearn DLL restriction.")