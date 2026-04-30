# run.py
# Entry point to start the Flask development server.
# Run with: python run.py

from app import app

if __name__ == '__main__':
    app.run(debug=True)
