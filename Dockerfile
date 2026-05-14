# Menggunakan image python dasar
FROM python:3.12-slim

# Set working directory di dalam container
WORKDIR /app

# Salin semua file ke dalam container
COPY . /app

# Install library yang dibutuhkan
RUN pip install mlflow scikit-learn pandas dagshub

# Perintah untuk menjalankan training saat container dijalankan
CMD ["python", "MLProject_Folder/modelling.py"]