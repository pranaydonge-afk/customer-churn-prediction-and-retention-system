from db import get_connection

try:
    conn = get_connection()

    if conn.is_connected():
        print("MySQL connection successful!")

        cursor = conn.cursor()
        cursor.execute("SHOW TABLES")

        print("\nAvailable tables:")
        for table in cursor.fetchall():
            print(table[0])

        cursor.close()
        conn.close()

except Exception as e:
    print("MySQL connection failed!")
    print("Error:", e)