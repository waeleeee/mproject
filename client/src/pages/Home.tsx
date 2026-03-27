import { useAuth } from "@/_core/hooks/useAuth";
import { Button } from "@/components/ui/button";
import { useLocation } from "wouter";
import { ArrowRight, BarChart3, Brain, Database, Zap } from "lucide-react";

export default function Home() {
  const { user, isAuthenticated, logout } = useAuth();
  const [, setLocation] = useLocation();

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-slate-800 to-slate-900">
      {/* Navigation */}
      <nav className="border-b border-slate-700 bg-slate-900/50 backdrop-blur">
        <div className="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Zap className="w-8 h-8 text-green-500" />
            <h1 className="text-2xl font-bold text-white">Eco-Smart Classifier</h1>
          </div>
          <div className="flex items-center gap-4">
            {isAuthenticated ? (
              <>
                <span className="text-slate-300 text-sm">{user?.name}</span>
                <Button variant="outline" size="sm" onClick={() => logout()}>
                  Logout
                </Button>
              </>
            ) : null}
          </div>
        </div>
      </nav>

      {/* Hero Section */}
      <div className="max-w-7xl mx-auto px-6 py-20">
        <div className="text-center mb-16">
          <h2 className="text-5xl font-bold text-white mb-4">Waste Classification & Valuation</h2>
          <p className="text-xl text-slate-400 mb-8">Advanced ML pipeline for intelligent waste management</p>
          <Button
            size="lg"
            className="bg-green-600 hover:bg-green-700 text-white"
            onClick={() => setLocation("/dashboard")}
          >
            Go to Dashboard <ArrowRight className="ml-2 w-5 h-5" />
          </Button>
        </div>

        {/* Features Grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-16">
          <div className="bg-slate-800 border border-slate-700 rounded-lg p-6 hover:border-green-500 transition">
            <Database className="w-8 h-8 text-green-500 mb-3" />
            <h3 className="text-lg font-semibold text-white mb-2">Data Exploration</h3>
            <p className="text-slate-400 text-sm">Comprehensive EDA with 10,500+ waste samples</p>
          </div>

          <div className="bg-slate-800 border border-slate-700 rounded-lg p-6 hover:border-blue-500 transition">
            <Brain className="w-8 h-8 text-blue-500 mb-3" />
            <h3 className="text-lg font-semibold text-white mb-2">ML Models</h3>
            <p className="text-slate-400 text-sm">95%+ accuracy with tuned Random Forest</p>
          </div>

          <div className="bg-slate-800 border border-slate-700 rounded-lg p-6 hover:border-purple-500 transition">
            <BarChart3 className="w-8 h-8 text-purple-500 mb-3" />
            <h3 className="text-lg font-semibold text-white mb-2">Clustering</h3>
            <p className="text-slate-400 text-sm">3 optimal clusters with anomaly detection</p>
          </div>

          <div className="bg-slate-800 border border-slate-700 rounded-lg p-6 hover:border-orange-500 transition">
            <Zap className="w-8 h-8 text-orange-500 mb-3" />
            <h3 className="text-lg font-semibold text-white mb-2">NLP Processing</h3>
            <p className="text-slate-400 text-sm">Text analysis with TF-IDF & embeddings</p>
          </div>
        </div>

        {/* Key Metrics */}
        <div className="bg-slate-800 border border-slate-700 rounded-lg p-8 mb-16">
          <h3 className="text-2xl font-bold text-white mb-6">Project Metrics</h3>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-6">
            <div>
              <p className="text-slate-400 text-sm mb-1">Dataset Size</p>
              <p className="text-3xl font-bold text-green-500">10,500</p>
              <p className="text-xs text-slate-500">waste samples</p>
            </div>
            <div>
              <p className="text-slate-400 text-sm mb-1">Model Accuracy</p>
              <p className="text-3xl font-bold text-blue-500">95.11%</p>
              <p className="text-xs text-slate-500">test set</p>
            </div>
            <div>
              <p className="text-slate-400 text-sm mb-1">Clusters</p>
              <p className="text-3xl font-bold text-purple-500">3</p>
              <p className="text-xs text-slate-500">optimal k</p>
            </div>
            <div>
              <p className="text-slate-400 text-sm mb-1">Anomalies</p>
              <p className="text-3xl font-bold text-orange-500">523</p>
              <p className="text-xs text-slate-500">detected</p>
            </div>
          </div>
        </div>

        {/* CTA */}
        <div className="text-center">
          <Button
            size="lg"
            className="bg-green-600 hover:bg-green-700 text-white"
            onClick={() => setLocation("/dashboard")}
          >
            Explore the Dashboard <ArrowRight className="ml-2 w-5 h-5" />
          </Button>
        </div>
      </div>
    </div>
  );
}
