# Push to GitHub and Deploy

## Push to GitHub

```powershell
git init
git add .
git commit -m "Initial smart attendance app"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

Create the empty repository on GitHub before running `git remote add origin`.

## Deploy on Render

1. Go to https://render.com and create a new Web Service.
2. Connect your GitHub repository.
3. Use these settings:
   - Runtime: Python
   - Build command: `pip install -r requirements.txt`
   - Start command: `waitress-serve --host=0.0.0.0 --port=$PORT app:app`
4. Add an environment variable:
   - `SMART_ATTENDANCE_SECRET`: any long random secret value
5. Deploy.

## Important

The `.gitignore` excludes face images, the trained face model, attendance captures, and the SQLite database because they can contain private biometric/student data.

If you need the live site to recognize enrolled students, use a private repository and secure storage for the face model/data, or add a deployment database/storage setup instead of committing personal data to GitHub.