# 🌿 Eco-Smart Classifier

Waste Classification & Price Estimation Dashboard — an advanced ML pipeline for intelligent waste management.

## 📋 Prerequisites

- **Node.js** (v18 or later) — [Download](https://nodejs.org/)
- **pnpm** — Install globally:
  ```bash
  npm install -g pnpm
  ```

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/waeleeee/mproject.git
cd mproject
```

### 2. Install dependencies
```bash
pnpm install
```

### 3. Run the development server
```bash
pnpm run dev
```

### 4. Open in browser
Navigate to **http://localhost:3000**

- **Home page**: `http://localhost:3000/`
- **Dashboard**: `http://localhost:3000/dashboard`

## 📊 Dashboard Features

| Tab | Description |
|-----|-------------|
| **Data Dashboard** | Dataset statistics, category distribution pie chart, source distribution bar chart, clustering analysis |
| **Manual Prediction** | Adjust physical property sliders (poids, volume, conductivité, opacité, rigidité) → get waste classification with confidence scores and price estimation |
| **NLP Assistant** | Enter a French text description of waste → get automatic classification with detected keywords |
| **Model Comparison** | Compare ML model performance (Random Forest, Gradient Boosting, Logistic Regression, SVM) |

## 🗂 Project Structure

```
eco-smart-classifier/
├── client/              # React frontend (Vite)
│   ├── src/
│   │   ├── pages/       # Home, Dashboard, NotFound
│   │   ├── components/  # UI components (shadcn/ui)
│   │   └── lib/         # tRPC client, utilities
│   └── index.html
├── server/              # Express + tRPC backend
│   ├── _core/           # Server core (vite, oauth, trpc)
│   ├── routers.ts       # API routes
│   └── db.ts            # Database layer
├── shared/              # Shared types and constants
├── ml_pipeline/         # Python ML scripts
├── notebooks/           # Jupyter notebooks
├── data/                # Dataset files
├── models/              # Trained ML models
└── package.json
```

## 🛠 Tech Stack

- **Frontend**: React 19, TypeScript, Tailwind CSS v4, Recharts, shadcn/ui
- **Backend**: Express, tRPC, Drizzle ORM
- **Build**: Vite 7, pnpm
- **ML Pipeline**: Python (scikit-learn, pandas, numpy)

## 📝 Available Scripts

| Command | Description |
|---------|-------------|
| `pnpm run dev` | Start development server |
| `pnpm run build` | Build for production |
| `pnpm run start` | Run production build |
| `pnpm run check` | TypeScript type check |
| `pnpm run test` | Run tests |
| `pnpm run format` | Format code with Prettier |
