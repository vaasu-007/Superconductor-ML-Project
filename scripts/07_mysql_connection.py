import mysql.connector
import getpass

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

    if connection.is_connected():
        print("Successfully connected to MySQL!")

    cursor = connection.cursor()
    cursor.execute("SELECT COUNT(*) FROM superconductor_data")

    result = cursor.fetchone()
    print("Total records in MySQL:", result[0])

except mysql.connector.Error as error:
    print("MySQL Error:", error)

finally:
    if cursor is not None:
        cursor.close()

    if connection is not None and connection.is_connected():
        connection.close()
        print("MySQL connection closed.")