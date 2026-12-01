# Option A Deployment Guide: Vercel (Frontend) + Render (Docker ML Backend)

This project is pre-configured for **Option A** split deployment:
- **Backend (`Dockerfile`, `render.yaml`, `requirements-backend.txt`)** runs FastAPI + PyTorch + Scikit-learn inside a Docker container on **Render** (free tier).
- **Frontend (`frontend/`, `frontend/vercel.json`)** runs the compiled React + TypeScript SPA on **Vercel** CDN and proxies `/api/*` requests to your Render backend.

---

## Step 1: Push Project to GitHub
Open PowerShell inside your Downloads project folder:
```powershell
cd C:\Users\saketh\Downloads\cinepulse-sentiment-ai
git init
git add .
git commit -m "CinePulse Sentiment AI - Option A deployment ready"
git branch -M main
git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/cinepulse-sentiment-ai.git
git push -u origin main
```

---

## Step 2: Deploy the ML Backend on Render
1. Log in to **https://render.com** with your GitHub account.
2. Click **New +** -> **Blueprint** (or **Web Service**).
3. Select your `cinepulse-sentiment-ai` repository.
4. Render automatically detects `render.yaml` (`runtime: docker`, `healthCheckPath: /api/health`). Click **Apply / Create Web Service**.
5. Wait for the Docker build to finish (~3–5 minutes) and copy your live backend URL, e.g.:
   `https://cinepulse-sentiment-ai.onrender.com`
6. Verify it is live by visiting:
   `https://cinepulse-sentiment-ai.onrender.com/api/health`

*(Note: On Render's free tier, the service sleeps after 15 minutes of inactivity and wakes up on the first request in ~30 seconds.)*

---

## Step 3: Point `frontend/vercel.json` to Your Render URL
Edit `frontend/vercel.json` and replace `YOUR-BACKEND-URL.onrender.com` with your actual Render URL:
```json
{
  "rewrites": [
    {
      "source": "/api/:path*",
      "destination": "https://cinepulse-sentiment-ai.onrender.com/api/:path*"
    },
    {
      "source": "/(.*)",
      "destination": "/index.html"
    }
  ]
}
```
Commit and push that change:
```powershell
git add frontend/vercel.json
git commit -m "Configure Vercel API proxy to Render backend"
git push
```

---

## Step 4: Deploy Frontend on Vercel
**Either via Vercel Dashboard (easiest):**
1. Go to **https://vercel.com/new** and import your `cinepulse-sentiment-ai` GitHub repository.
2. Under **Root Directory**, click **Edit** and select **`frontend`**.
3. Confirm Framework Preset is **Vite**, Build Command is `npm run build`, and Output Directory is `dist`.
4. Click **Deploy**.

**Or via Vercel CLI from PowerShell:**
```powershell
cd C:\Users\saketh\Downloads\cinepulse-sentiment-ai\frontend
npx vercel --prod
```

Once deployed, your Vercel URL (e.g. `https://cinepulse-sentiment-ai.vercel.app`) will serve the UI globally and route all `/api/*` calls seamlessly to your PyTorch + FastAPI backend on Render.
