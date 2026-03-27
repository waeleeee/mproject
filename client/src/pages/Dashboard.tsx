import { useState } from 'react';
import { useLocation } from 'wouter';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Slider } from '@/components/ui/slider';
import { Button } from '@/components/ui/button';
import { Label } from '@/components/ui/label';
import { BarChart, Bar, PieChart, Pie, Cell, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import { ArrowLeft, Loader2 } from 'lucide-react';

const WASTE_CATEGORIES = ['Papier', 'Plastique', 'Verre', 'Métal'] as const;
type WasteCategory = typeof WASTE_CATEGORIES[number];

const CATEGORY_COLORS: Record<WasteCategory, string> = {
  'Papier': '#8b4513',
  'Plastique': '#ff6b6b',
  'Verre': '#4ecdc4',
  'Métal': '#95a5a6'
};

// Price ranges per kg for each waste category (€)
const CATEGORY_PRICES: Record<WasteCategory, { min: number; max: number }> = {
  'Papier': { min: 0.05, max: 0.15 },
  'Plastique': { min: 0.10, max: 0.40 },
  'Verre': { min: 0.02, max: 0.08 },
  'Métal': { min: 0.20, max: 1.50 },
};

// NLP keyword mapping for French waste descriptions
const NLP_KEYWORDS: Record<WasteCategory, string[]> = {
  'Papier': ['papier', 'carton', 'journal', 'magazine', 'feuille', 'cellulose', 'fibre', 'souple', 'léger', 'imprimé', 'recyclable', 'emballage papier', 'kraft'],
  'Plastique': ['plastique', 'bouteille', 'pet', 'pehd', 'polymère', 'synthétique', 'flexible', 'film', 'sac', 'emballage', 'résine', 'polystyrène', 'pvc'],
  'Verre': ['verre', 'vitre', 'bouteille verre', 'transparent', 'cristal', 'fragile', 'cassable', 'silice', 'flacon', 'bocal', 'vitrine'],
  'Métal': ['métal', 'metal', 'fer', 'acier', 'aluminium', 'cuivre', 'canette', 'boîte', 'ferraille', 'conducteur', 'magnétique', 'rigide', 'lourde', 'dense', 'inox', 'zinc', 'étain'],
};

interface PredictionResult {
  category: WasteCategory;
  confidences: Record<WasteCategory, number>;
  price: number;
}

interface NlpResult {
  category: WasteCategory;
  confidence: number;
  keywords: string[];
}

// Rule-based classifier using physical properties
function classifyByProperties(
  poids: number,
  volume: number,
  conductivite: number,
  opacite: number,
  rigidite: number
): PredictionResult {
  // Calculate raw scores for each category based on feature proximity
  const density = volume > 0 ? poids / volume : 0;

  const scores: Record<WasteCategory, number> = {
    // Métal: high conductivity, high rigidity, high density
    'Métal': (conductivite * 3) + (rigidite * 2) + (density > 1 ? 2 : density * 2) + (opacite * 1),
    // Verre: low conductivity, high rigidity, transparent (low opacity)
    'Verre': ((1 - conductivite) * 2) + (rigidite * 2.5) + ((1 - opacite) * 3) + (density > 0.5 ? 1 : 0),
    // Papier: low conductivity, low rigidity, high opacity, low density
    'Papier': ((1 - conductivite) * 2) + ((1 - rigidite) * 2.5) + (opacite * 2) + (density < 0.3 ? 1.5 : 0),
    // Plastique: low conductivity, medium rigidity, variable opacity
    'Plastique': ((1 - conductivite) * 2) + (rigidite * 1) + ((1 - rigidite) * 1) + (opacite * 1.5) + (density < 0.5 ? 1 : 0),
  };

  // Normalize into confidence percentages
  const totalScore = Object.values(scores).reduce((sum, s) => sum + s, 0);
  const confidences: Record<WasteCategory, number> = {} as any;
  let bestCategory: WasteCategory = 'Papier';
  let bestScore = 0;

  for (const cat of WASTE_CATEGORIES) {
    confidences[cat] = totalScore > 0 ? (scores[cat] / totalScore) * 100 : 25;
    if (confidences[cat] > bestScore) {
      bestScore = confidences[cat];
      bestCategory = cat;
    }
  }

  // Calculate price based on category and weight
  const priceRange = CATEGORY_PRICES[bestCategory];
  const qualityFactor = bestScore / 100; // Higher confidence = higher quality
  const pricePerKg = priceRange.min + (priceRange.max - priceRange.min) * qualityFactor;
  const price = poids * pricePerKg;

  return { category: bestCategory, confidences, price };
}

// NLP classifier using keyword matching
function classifyByText(text: string): NlpResult {
  const lowerText = text.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '');
  const normalizedText = text.toLowerCase();

  const matchedKeywords: string[] = [];
  const scores: Record<WasteCategory, number> = {
    'Papier': 0,
    'Plastique': 0,
    'Verre': 0,
    'Métal': 0,
  };

  for (const cat of WASTE_CATEGORIES) {
    for (const keyword of NLP_KEYWORDS[cat]) {
      const normalizedKeyword = keyword.normalize('NFD').replace(/[\u0300-\u036f]/g, '');
      if (lowerText.includes(normalizedKeyword) || normalizedText.includes(keyword)) {
        scores[cat] += 1;
        if (!matchedKeywords.includes(keyword)) {
          matchedKeywords.push(keyword);
        }
      }
    }
  }

  // Find best category
  let bestCategory: WasteCategory = 'Papier';
  let bestScore = 0;
  const totalScore = Object.values(scores).reduce((sum, s) => sum + s, 0);

  for (const cat of WASTE_CATEGORIES) {
    if (scores[cat] > bestScore) {
      bestScore = scores[cat];
      bestCategory = cat;
    }
  }

  const confidence = totalScore > 0 ? (bestScore / totalScore) * 100 : 0;

  return {
    category: bestCategory,
    confidence: Math.min(confidence, 99.5),
    keywords: matchedKeywords,
  };
}

// Static data for the dashboard
const categoryDistribution = [
  { name: 'Papier', value: 1623, fill: '#8b4513' },
  { name: 'Plastique', value: 1956, fill: '#ff6b6b' },
  { name: 'Verre', value: 1810, fill: '#4ecdc4' },
  { name: 'Métal', value: 1601, fill: '#95a5a6' }
];

const sourceDistribution = [
  { name: 'Usine_B', value: 3156 },
  { name: 'Usine_A', value: 2892 },
  { name: 'Centre_Tri', value: 2456 },
  { name: 'Collecte_Citoyenne', value: 1996 }
];

const clusterData = [
  { name: 'Cluster 0 (Verre)', samples: 2660, category: 'Verre', percentage: 25.3 },
  { name: 'Cluster 1 (Léger)', samples: 5415, category: 'Plastique/Papier', percentage: 51.6 },
  { name: 'Cluster 2 (Métal)', samples: 2425, category: 'Métal', percentage: 23.1 }
];

const modelComparison = [
  { model: 'Random Forest', accuracy: 0.9511, f1: 0.9273, precision: 0.9047 },
  { model: 'Gradient Boosting', accuracy: 0.9505, f1: 0.9270, precision: 0.9046 },
  { model: 'Logistic Regression', accuracy: 0.9276, f1: 0.9062, precision: 0.8857 },
  { model: 'SVM', accuracy: 0.9441, f1: 0.9205, precision: 0.8980 }
];

const dataStats = {
  totalSamples: 10500,
  missingValues: 1050,
  anomalies: 523,
  avgWeight: 52.3,
  avgVolume: 98.5
};

export default function Dashboard() {
  const [, setLocation] = useLocation();

  // Prediction state
  const [poids, setPoids] = useState(50);
  const [volume, setVolume] = useState(50);
  const [conductivite, setConductivite] = useState(0.5);
  const [opacite, setOpacite] = useState(0.5);
  const [rigidite, setRigidite] = useState(0.5);
  const [predictionResult, setPredictionResult] = useState<PredictionResult | null>(null);
  const [isPredicting, setIsPredicting] = useState(false);

  // NLP state
  const [textInput, setTextInput] = useState('');
  const [nlpResult, setNlpResult] = useState<NlpResult | null>(null);
  const [isClassifying, setIsClassifying] = useState(false);

  const handlePredict = () => {
    setIsPredicting(true);
    // Simulate a small delay for UX
    setTimeout(() => {
      const result = classifyByProperties(poids, volume, conductivite, opacite, rigidite);
      setPredictionResult(result);
      setIsPredicting(false);
    }, 500);
  };

  const handleNlpClassify = () => {
    if (!textInput.trim()) return;
    setIsClassifying(true);
    setTimeout(() => {
      const result = classifyByText(textInput);
      setNlpResult(result);
      setIsClassifying(false);
    }, 600);
  };

  return (
    <div className="w-full min-h-screen bg-gradient-to-br from-slate-50 to-slate-100 p-6">
      <div className="max-w-7xl mx-auto">
        {/* Header */}
        <div className="mb-8 flex items-center gap-4">
          <Button variant="outline" size="sm" onClick={() => setLocation('/')}>
            <ArrowLeft className="w-4 h-4 mr-1" /> Home
          </Button>
          <div>
            <h1 className="text-4xl font-bold text-slate-900 mb-1">Eco-Smart Classifier</h1>
            <p className="text-lg text-slate-600">Waste Classification & Price Estimation Dashboard</p>
          </div>
        </div>

        {/* Main Tabs */}
        <Tabs defaultValue="dashboard" className="w-full">
          <TabsList className="grid w-full grid-cols-4 mb-6">
            <TabsTrigger value="dashboard">Data Dashboard</TabsTrigger>
            <TabsTrigger value="prediction">Manual Prediction</TabsTrigger>
            <TabsTrigger value="nlp">NLP Assistant</TabsTrigger>
            <TabsTrigger value="models">Model Comparison</TabsTrigger>
          </TabsList>

          {/* ============ Data Dashboard Tab ============ */}
          <TabsContent value="dashboard" className="space-y-6">
            {/* Statistics Cards */}
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-4">
              <Card>
                <CardHeader className="pb-3">
                  <CardTitle className="text-sm font-medium text-slate-600">Total Samples</CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="text-3xl font-bold text-slate-900">{dataStats.totalSamples.toLocaleString()}</div>
                </CardContent>
              </Card>

              <Card>
                <CardHeader className="pb-3">
                  <CardTitle className="text-sm font-medium text-slate-600">Missing Values</CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="text-3xl font-bold text-orange-600">{dataStats.missingValues}</div>
                  <p className="text-xs text-slate-500 mt-1">~10% of dataset</p>
                </CardContent>
              </Card>

              <Card>
                <CardHeader className="pb-3">
                  <CardTitle className="text-sm font-medium text-slate-600">Anomalies</CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="text-3xl font-bold text-red-600">{dataStats.anomalies}</div>
                  <p className="text-xs text-slate-500 mt-1">5% detected</p>
                </CardContent>
              </Card>

              <Card>
                <CardHeader className="pb-3">
                  <CardTitle className="text-sm font-medium text-slate-600">Avg Weight (kg)</CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="text-3xl font-bold text-slate-900">{dataStats.avgWeight}</div>
                </CardContent>
              </Card>

              <Card>
                <CardHeader className="pb-3">
                  <CardTitle className="text-sm font-medium text-slate-600">Avg Volume (L)</CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="text-3xl font-bold text-slate-900">{dataStats.avgVolume}</div>
                </CardContent>
              </Card>
            </div>

            {/* Charts */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {/* Category Distribution */}
              <Card>
                <CardHeader>
                  <CardTitle>Waste Category Distribution</CardTitle>
                </CardHeader>
                <CardContent>
                  <ResponsiveContainer width="100%" height={300}>
                    <PieChart>
                      <Pie
                        data={categoryDistribution}
                        cx="50%"
                        cy="50%"
                        labelLine={false}
                        label={({ name, value }) => `${name}: ${value}`}
                        outerRadius={80}
                        fill="#8884d8"
                        dataKey="value"
                      >
                        {categoryDistribution.map((entry, index) => (
                          <Cell key={`cell-${index}`} fill={entry.fill} />
                        ))}
                      </Pie>
                      <Tooltip />
                    </PieChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>

              {/* Source Distribution */}
              <Card>
                <CardHeader>
                  <CardTitle>Collection Source Distribution</CardTitle>
                </CardHeader>
                <CardContent>
                  <ResponsiveContainer width="100%" height={300}>
                    <BarChart data={sourceDistribution}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="name" angle={-45} textAnchor="end" height={80} />
                      <YAxis />
                      <Tooltip />
                      <Bar dataKey="value" fill="#3b82f6" />
                    </BarChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>
            </div>

            {/* Clustering Results */}
            <Card>
              <CardHeader>
                <CardTitle>Clustering Analysis (K=3)</CardTitle>
                <CardDescription>Optimal clusters identified by Silhouette Score (0.6228)</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  {clusterData.map((cluster, idx) => (
                    <div key={idx} className="p-4 border rounded-lg bg-slate-50">
                      <h4 className="font-semibold text-slate-900">{cluster.name}</h4>
                      <p className="text-sm text-slate-600 mt-1">Samples: {cluster.samples}</p>
                      <p className="text-sm text-slate-600">{cluster.percentage}% of dataset</p>
                      <p className="text-xs text-slate-500 mt-2">Primary: {cluster.category}</p>
                    </div>
                  ))}
                </div>
              </CardContent>
            </Card>
          </TabsContent>

          {/* ============ Manual Prediction Tab ============ */}
          <TabsContent value="prediction" className="space-y-6">
            <Card>
              <CardHeader>
                <CardTitle>Manual Waste Classification</CardTitle>
                <CardDescription>Adjust sliders to set physical properties, then click "Get Prediction"</CardDescription>
              </CardHeader>
              <CardContent className="space-y-6">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  {/* Input Controls */}
                  <div className="space-y-6">
                    <div>
                      <Label className="text-base font-semibold">Poids (kg): {poids.toFixed(1)}</Label>
                      <Slider
                        value={[poids]}
                        onValueChange={(val) => setPoids(val[0])}
                        min={0}
                        max={200}
                        step={1}
                        className="mt-2"
                      />
                    </div>

                    <div>
                      <Label className="text-base font-semibold">Volume (L): {volume.toFixed(1)}</Label>
                      <Slider
                        value={[volume]}
                        onValueChange={(val) => setVolume(val[0])}
                        min={0}
                        max={500}
                        step={1}
                        className="mt-2"
                      />
                    </div>

                    <div>
                      <Label className="text-base font-semibold">Conductivité: {conductivite.toFixed(2)}</Label>
                      <Slider
                        value={[conductivite]}
                        onValueChange={(val) => setConductivite(val[0])}
                        min={0}
                        max={1}
                        step={0.01}
                        className="mt-2"
                      />
                    </div>

                    <div>
                      <Label className="text-base font-semibold">Opacité: {opacite.toFixed(2)}</Label>
                      <Slider
                        value={[opacite]}
                        onValueChange={(val) => setOpacite(val[0])}
                        min={0}
                        max={1}
                        step={0.01}
                        className="mt-2"
                      />
                    </div>

                    <div>
                      <Label className="text-base font-semibold">Rigidité: {rigidite.toFixed(2)}</Label>
                      <Slider
                        value={[rigidite]}
                        onValueChange={(val) => setRigidite(val[0])}
                        min={0}
                        max={1}
                        step={0.01}
                        className="mt-2"
                      />
                    </div>
                  </div>

                  {/* Prediction Results */}
                  <div className="bg-gradient-to-br from-blue-50 to-indigo-50 p-6 rounded-lg border-2 border-blue-200">
                    <h3 className="text-lg font-semibold text-slate-900 mb-4">Prediction Results</h3>

                    {isPredicting ? (
                      <div className="flex flex-col items-center justify-center py-12">
                        <Loader2 className="w-8 h-8 text-blue-500 animate-spin mb-2" />
                        <p className="text-slate-500">Classifying...</p>
                      </div>
                    ) : predictionResult ? (
                      <div className="space-y-4">
                        <div>
                          <p className="text-sm text-slate-600 mb-2">Predicted Category:</p>
                          <div className="text-3xl font-bold" style={{ color: CATEGORY_COLORS[predictionResult.category] }}>
                            {predictionResult.category}
                          </div>
                        </div>

                        <div>
                          <p className="text-sm text-slate-600 mb-2">Confidence Scores:</p>
                          <div className="space-y-2">
                            {WASTE_CATEGORIES.map((cat) => (
                              <div key={cat} className="flex items-center gap-2">
                                <span className="text-xs font-medium text-slate-600 w-20">{cat}</span>
                                <div className="flex-1 bg-slate-200 rounded-full h-3">
                                  <div
                                    className="h-3 rounded-full transition-all duration-500"
                                    style={{
                                      width: `${predictionResult.confidences[cat]}%`,
                                      backgroundColor: CATEGORY_COLORS[cat],
                                    }}
                                  />
                                </div>
                                <span className="text-xs font-mono text-slate-600 w-12 text-right">
                                  {predictionResult.confidences[cat].toFixed(1)}%
                                </span>
                              </div>
                            ))}
                          </div>
                        </div>

                        <div className="pt-4 border-t border-blue-200">
                          <p className="text-sm text-slate-600 mb-2">Estimated Resale Price:</p>
                          <div className="text-2xl font-bold text-green-600">€ {predictionResult.price.toFixed(2)}</div>
                          <p className="text-xs text-slate-500 mt-1">Based on {poids} kg of {predictionResult.category}</p>
                        </div>
                      </div>
                    ) : (
                      <div className="flex flex-col items-center justify-center py-12 text-center">
                        <p className="text-slate-400 mb-2">Adjust the sliders and click the button below</p>
                        <p className="text-xs text-slate-400">to classify this waste sample</p>
                      </div>
                    )}

                    <Button onClick={handlePredict} className="w-full mt-4" disabled={isPredicting}>
                      {isPredicting ? (
                        <>
                          <Loader2 className="w-4 h-4 mr-2 animate-spin" /> Classifying...
                        </>
                      ) : (
                        'Get Prediction'
                      )}
                    </Button>
                  </div>
                </div>
              </CardContent>
            </Card>
          </TabsContent>

          {/* ============ NLP Assistant Tab ============ */}
          <TabsContent value="nlp" className="space-y-6">
            <Card>
              <CardHeader>
                <CardTitle>NLP-Based Classification Assistant</CardTitle>
                <CardDescription>Describe the waste in French and get instant classification</CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <div>
                  <Label htmlFor="description" className="text-base font-semibold">Waste Description</Label>
                  <textarea
                    id="description"
                    placeholder="Enter a detailed description of the waste material (e.g., 'Lot de papier récupéré dans un site non renseigné. Poids léger de 16.7 kg, volume moyen. Matériau souple, non conducteur, aspect très opaque.')"
                    value={textInput}
                    onChange={(e) => setTextInput(e.target.value)}
                    className="w-full mt-2 p-3 border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500 min-h-32 bg-white"
                  />
                </div>

                <Button
                  onClick={handleNlpClassify}
                  className="w-full"
                  disabled={isClassifying || !textInput.trim()}
                >
                  {isClassifying ? (
                    <>
                      <Loader2 className="w-4 h-4 mr-2 animate-spin" /> Analyzing text...
                    </>
                  ) : (
                    'Classify from Description'
                  )}
                </Button>

                {isClassifying ? (
                  <div className="bg-slate-50 p-6 rounded-lg border border-slate-200 flex flex-col items-center">
                    <Loader2 className="w-6 h-6 text-blue-500 animate-spin mb-2" />
                    <p className="text-slate-500">Processing description...</p>
                  </div>
                ) : nlpResult ? (
                  <div className="bg-slate-50 p-4 rounded-lg border border-slate-200">
                    <h4 className="font-semibold text-slate-900 mb-3">Classification Result</h4>
                    <div className="space-y-3">
                      <div className="flex items-center gap-3">
                        <span className="font-medium text-sm">Category:</span>
                        <span
                          className="text-lg font-bold px-3 py-1 rounded-full"
                          style={{
                            color: CATEGORY_COLORS[nlpResult.category],
                            backgroundColor: CATEGORY_COLORS[nlpResult.category] + '20',
                          }}
                        >
                          {nlpResult.category}
                        </span>
                      </div>
                      <p className="text-sm">
                        <span className="font-medium">Confidence:</span>{' '}
                        <span className={`font-semibold ${nlpResult.confidence > 50 ? 'text-green-600' : nlpResult.confidence > 25 ? 'text-yellow-600' : 'text-red-600'}`}>
                          {nlpResult.confidence.toFixed(1)}%
                        </span>
                      </p>
                      {nlpResult.keywords.length > 0 && (
                        <div>
                          <span className="font-medium text-sm">Detected Keywords:</span>
                          <div className="flex flex-wrap gap-1.5 mt-1.5">
                            {nlpResult.keywords.map((kw, i) => (
                              <span key={i} className="px-2 py-0.5 bg-blue-100 text-blue-700 text-xs rounded-full font-medium">
                                {kw}
                              </span>
                            ))}
                          </div>
                        </div>
                      )}
                      {nlpResult.keywords.length === 0 && (
                        <div className="p-3 bg-yellow-50 border border-yellow-200 rounded text-sm text-yellow-700">
                          No waste-related keywords detected. Try using French terms like "papier", "plastique", "verre", "métal", "souple", "rigide", "conducteur", "opaque", etc.
                        </div>
                      )}

                      {/* Price estimate for NLP */}
                      <div className="pt-3 border-t border-slate-200">
                        <p className="text-sm text-slate-600 mb-1">Estimated Price Range:</p>
                        <p className="text-lg font-bold text-green-600">
                          € {CATEGORY_PRICES[nlpResult.category].min.toFixed(2)} – {CATEGORY_PRICES[nlpResult.category].max.toFixed(2)} / kg
                        </p>
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="bg-slate-50 p-6 rounded-lg border border-slate-200 text-center">
                    <p className="text-slate-400">Enter a description above and click "Classify" to see results</p>
                  </div>
                )}
              </CardContent>
            </Card>
          </TabsContent>

          {/* ============ Model Comparison Tab ============ */}
          <TabsContent value="models" className="space-y-6">
            <Card>
              <CardHeader>
                <CardTitle>Model Performance Comparison</CardTitle>
                <CardDescription>Comparison of different classification algorithms</CardDescription>
              </CardHeader>
              <CardContent>
                <ResponsiveContainer width="100%" height={400}>
                  <BarChart data={modelComparison}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="model" />
                    <YAxis domain={[0.85, 1]} />
                    <Tooltip formatter={(value: number) => `${(value * 100).toFixed(2)}%`} />
                    <Legend />
                    <Bar dataKey="accuracy" fill="#3b82f6" name="Accuracy" />
                    <Bar dataKey="f1" fill="#10b981" name="F1-Score" />
                    <Bar dataKey="precision" fill="#f59e0b" name="Precision" />
                  </BarChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              <Card>
                <CardHeader>
                  <CardTitle>Best Model</CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="space-y-3">
                    <div>
                      <p className="text-sm text-slate-600">Model Name</p>
                      <p className="text-lg font-semibold text-slate-900">Random Forest (Tuned)</p>
                    </div>
                    <div>
                      <p className="text-sm text-slate-600">Test Accuracy</p>
                      <p className="text-lg font-semibold text-green-600">95.11%</p>
                    </div>
                    <div>
                      <p className="text-sm text-slate-600">F1-Score</p>
                      <p className="text-lg font-semibold text-slate-900">0.9273</p>
                    </div>
                  </div>
                </CardContent>
              </Card>

              <Card>
                <CardHeader>
                  <CardTitle>Hyperparameters</CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="space-y-2 text-sm">
                    <p><span className="font-medium">n_estimators:</span> 50</p>
                    <p><span className="font-medium">max_depth:</span> 20</p>
                    <p><span className="font-medium">min_samples_split:</span> 10</p>
                    <p><span className="font-medium">Tuning Method:</span> GridSearchCV</p>
                  </div>
                </CardContent>
              </Card>
            </div>
          </TabsContent>
        </Tabs>
      </div>
    </div>
  );
}
