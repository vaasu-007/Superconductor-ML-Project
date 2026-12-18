import mysql.connector

# Connect Python to MySQL
connection = mysql.connector.connect(
    host="localhost",
    user="root",
    password="Vasu1489:)",
    database="superconductor_db"
)

if connection.is_connected():
    print("Successfully connected to MySQL!")

# Execute SQL query
cursor = connection.cursor()

cursor.execute("SELECT COUNT(*) FROM superconductor_data")

result = cursor.fetchone()

print("Total records in MySQL:", result[0])

# Close connection
cursor.close()
connection.close()

print("MySQL connection closed.")