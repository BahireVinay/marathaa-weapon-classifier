# 1. Use an official lightweight Python runtime
FROM python:3.11-slim

# 2. Set the working directory
WORKDIR /app

# 3. Install modern system dependencies required by OpenCV
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 4. Copy the requirements file and install packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy the project (respecting .dockerignore)
COPY . .

# 6. Expose the Streamlit port
EXPOSE 8501

# 7. Command to run the application
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]