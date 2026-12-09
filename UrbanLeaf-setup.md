# UrbanLeaf frontend update

Extract the archive into the existing `evs project 2` directory so that its `frontend` folder merges with the project's `frontend` folder. Accept replacement of `frontend/src/App.tsx` and `frontend/dist/index.html` to switch to the updated UI. If you have independently edited either file, merge it first.

## Run locally

From the project root, start the existing API in PowerShell.

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

In a second PowerShell window, from the project root, start the existing frontend.

```powershell
cd frontend
npm.cmd run dev
```

Open the local URL Vite prints. The development proxy forwards image uploads to the API on port 8000. If the frontend dependencies are missing, run `npm.cmd ci` in `frontend` first. The scanner uses the existing model files at the project root.

## Production build

The archive includes the tested `frontend/dist` output. To rebuild after editing, run `npm.cmd run build` in `frontend`. Serve the contents of `dist` over HTTP and route `/api/predict` to FastAPI. Opening `dist/index.html` directly from a file browser does not provide this web server.

The scroll-controlled desktop and portrait films were made from the five project images. Reduced-motion mode uses two stills. Sound starts muted and runs only after the visitor enables it.
