# Gaze — Full-Screen ASCII Eye Experience

A full-screen HTML5 Canvas ASCII portrait animation built from a reference photograph (`assets/reference.webp`), featuring:
- **Center-point cloud intro** that expands outward into billowing mist and parts smoothly to reveal the face
- **3D-like depth parallax & camera orbit** centered on the face
- **Surroundings-scanning gaze** & **UV-warped natural eye blinking**
- **Built-in Web Audio ambient soundtrack** (with automatic support for your own `assets/music.mp3`)

## Adding Your Own Music (Optional)
Drop any MP3 file at `assets/music.mp3` and it will automatically play instead of the built-in ambient synthesizer when **Sound On** is clicked.

## Hosting on GitHub Pages
1. Initialize and push this folder to a GitHub repository:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: ASCII eye experience"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
2. On GitHub, open **Settings → Pages**.
3. Under **Build and deployment**, set **Source** to **Deploy from a branch**, select `main` / `/ (root)`, and click **Save**.
4. Your site will be live at `https://<your-username>.github.io/<your-repo>/`.
