import React, { useEffect, useState } from 'react';
import {
  LayoutDashboard,
  ListChecks,
  GitBranch,
  Scale,
  Sliders,
  Activity,
  BarChart3,
  Trophy,
  FlaskConical,
  Download,
  AlertTriangle,
  Plus,
  Upload,
  Trash2,
  Play,
} from 'lucide-react';
import {
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  ZAxis,
  CartesianGrid,
  Tooltip,
  LineChart,
  Line,
  Legend,
  BarChart,
  Bar,
} from 'recharts';
import { api } from './api/client';
import type { GraphData, OptimizationRun, PairCandidate, ProjectSummary, Requirement } from './types';
import { Pareto3DPlot } from './components/Pareto3DPlot';

type TabKey =
  | 'dashboard'
  | 'requirements'
  | 'graphs'
  | 'interactive'
  | 'optimize'
  | 'pareto'
  | 'final'
  | 'experiments';

export default function App() {
  const [tab, setTab] = useState<TabKey>('dashboard');
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [projectId, setProjectId] = useState<number | null>(null);
  const [requirements, setRequirements] = useState<Requirement[]>([]);
  const [searchQ, setSearchQ] = useState('');
  const [graphs, setGraphs] = useState<GraphData | null>(null);
  const [runs, setRuns] = useState<OptimizationRun[]>([]);
  const [activeRun, setActiveRun] = useState<OptimizationRun | null>(null);
  const [selectedSolIdx, setSelectedSolIdx] = useState<number>(0);
  const [pairCandidates, setPairCandidates] = useState<PairCandidate[]>([]);
  const [prefHistory, setPrefHistory] = useState<any[]>([]);
  const [expResults, setExpResults] = useState<any[]>([]);
  const [loading, setLoading] = useState(false);
  const [notice, setNotice] = useState<string>('');
  const [error, setError] = useState<string>('');

  // Form states
  const [newProjName, setNewProjName] = useState('');
  const [synthN, setSynthN] = useState(20);
  const [synthSeed, setSynthSeed] = useState(2046);
  const [reqForm, setReqForm] = useState<Requirement>({
    req_id: '',
    title: '',
    description: '',
    priority: 'Medium',
    req_type: 'Functional',
    estimated_effort: null,
    business_value: null,
    dependencies: [],
    stakeholder: '',
  });
  const [depTarget, setDepTarget] = useState('');
  const [depType, setDepType] = useState<'hard' | 'soft'>('hard');

  // Optimization parameters (Section 11)
  const [optCfg, setOptCfg] = useState({
    pop_size: 30,
    max_generations: 25,
    crossover_prob: 0.9,
    mutation_prob: 0.2,
    initialization: 'constraint_aware',
    base_crossover: 'tonella',
    deep_crossover_scheme: 'mbd_fhl_fa',
    deep_nc: 4,
    deep_nl: 3,
    mutation_type: 'hybrid',
    seed: 42,
    human_query_budget: 10,
    elicitation_criterion: 'information_gain',
  });

  const refreshProjects = async () => {
    try {
      const list = await api.listProjects();
      setProjects(list);
      if (list.length > 0 && projectId === null) {
        setProjectId(list[0].id);
      }
    } catch (e: any) {
      setError(e.message);
    }
  };

  const refreshProjectData = async (pid: number) => {
    try {
      const [reqs, g, rList, prefs] = await Promise.all([
        api.getRequirements(pid, searchQ),
        api.getGraphs(pid),
        api.listRuns(pid),
        api.getPreferences(pid),
      ]);
      setRequirements(reqs);
      setGraphs(g);
      setRuns(rList);
      setPrefHistory(prefs.history);
      if (rList.length > 0) {
        setActiveRun(rList[0]);
        setSelectedSolIdx(rList[0].metrics.knee_index ?? 0);
      } else {
        setActiveRun(null);
      }
    } catch (e: any) {
      setError(e.message);
    }
  };

  useEffect(() => {
    refreshProjects();
    api.getExperimentResults().then(setExpResults).catch(() => {});
  }, []);

  useEffect(() => {
    if (projectId !== null) refreshProjectData(projectId);
  }, [projectId]);

  const handleCreateProject = async () => {
    if (!newProjName.trim()) return;
    setError('');
    const created = await api.createProject(newProjName.trim(), '', 'real');
    setNewProjName('');
    await refreshProjects();
    setProjectId(created.id);
    setNotice('پروژه جدید ایجاد شد.');
  };

  const handleCreateSynthetic = async () => {
    setLoading(true);
    setError('');
    try {
      const created = await api.createSyntheticProject(synthN, synthSeed);
      await refreshProjects();
      setProjectId(created.id);
      setNotice(`پروژه مصنوعی با ${synthN} نیازمندی ایجاد شد.`);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const handleAddRequirement = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!projectId) return;
    setError('');
    try {
      await api.addRequirement(projectId, reqForm);
      setReqForm({
        req_id: '',
        title: '',
        description: '',
        priority: 'Medium',
        req_type: 'Functional',
        estimated_effort: null,
        business_value: null,
        dependencies: [],
        stakeholder: '',
      });
      await refreshProjectData(projectId);
      setNotice('نیازمندی با موفقیت ثبت شد.');
    } catch (err: any) {
      setError(err.message);
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (!projectId || !e.target.files?.[0]) return;
    setError('');
    try {
      const res = await api.importFile(projectId, e.target.files[0]);
      await refreshProjectData(projectId);
      setNotice(`${res.count} نیازمندی از فایل با موفقیت بارگذاری شد.`);
    } catch (err: any) {
      setError(err.message);
    }
  };

  const handleRunOptimization = async () => {
    if (!projectId) return;
    setLoading(true);
    setError('');
    try {
      const res = await api.runOptimization(projectId, optCfg);
      setActiveRun(res);
      setSelectedSolIdx(res.metrics.knee_index ?? 0);
      await refreshProjectData(projectId);
      setNotice(`بهینه‌سازی کامل شد! ${res.metrics.n_pareto} راه‌حل غیرمغلوب در ${res.elapsed_seconds} ثانیه تولید شد.`);
      setTab('pareto');
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleLoadNextPairs = async () => {
    if (!projectId) return;
    setError('');
    try {
      const pairs = await api.getNextPairs(projectId, optCfg.elicitation_criterion);
      setPairCandidates(pairs);
    } catch (err: any) {
      setError(err.message);
    }
  };

  const handleAnswerComparison = async (reqA: string, reqB: string, decision: string) => {
    if (!projectId) return;
    setError('');
    try {
      const res = await api.addPreference(projectId, { req_a: reqA, req_b: reqB, decision, confidence: 1.0 });
      if (res.has_conflict) {
        setError(`هشدار تعارض (چرخه) در ترجیحات انسانی شناسایی شد: ${res.conflicts.map((c) => c.join(' → ')).join(' | ')}`);
      } else {
        setNotice('ترجیح انسانی ثبت شد. می‌توانید بهینه‌سازی را با اطلاعات جدید ادامه دهید.');
      }
      await refreshProjectData(projectId);
      await handleLoadNextPairs();
    } catch (err: any) {
      setError(err.message);
    }
  };

  const currentProject = projects.find((p) => p.id === projectId) || null;
  const selectedSolution = activeRun?.pareto_front[selectedSolIdx] || null;
  const reqMap = new Map(requirements.map((r) => [r.req_id, r]));

  const navItems: { key: TabKey; label: string; icon: React.ReactNode }[] = [
    { key: 'dashboard', label: 'داشبورد', icon: <LayoutDashboard size={18} /> },
    { key: 'requirements', label: 'مدیریت نیازمندی‌ها', icon: <ListChecks size={18} /> },
    { key: 'graphs', label: 'گراف اولویت و وابستگی', icon: <GitBranch size={18} /> },
    { key: 'optimize', label: 'کنترل و پایش بهینه‌سازی', icon: <Sliders size={18} /> },
    { key: 'interactive', label: 'مقایسه زوجی تعاملی', icon: <Scale size={18} /> },
    { key: 'pareto', label: 'جبهه پارتو (2D / 3D)', icon: <BarChart3 size={18} /> },
    { key: 'final', label: 'اولویت‌بندی نهایی و خروجی', icon: <Trophy size={18} /> },
    { key: 'experiments', label: 'نتایج آزمایش‌های پژوهشی', icon: <FlaskConical size={18} /> },
  ];

  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900">
      {/* Sidebar */}
      <aside className="w-64 bg-slate-900 text-slate-100 flex flex-col shrink-0">
        <div className="p-5 border-b border-slate-800">
          <h1 className="text-base font-extrabold leading-relaxed text-sky-400">
            IMORP-NSGA2-DC
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            اولویت‌بندی تعاملی چندهدفه نیازمندی‌ها با NSGA-II و Deep Crossover
          </p>
        </div>

        <div className="p-4 border-b border-slate-800">
          <label className="text-xs text-slate-400 block mb-1.5">پروژه فعال:</label>
          <select
            className="w-full bg-slate-800 text-sm rounded-lg px-2.5 py-2 border border-slate-700"
            value={projectId ?? ''}
            onChange={(e) => setProjectId(Number(e.target.value))}
          >
            {projects.length === 0 && <option value="">پروژه‌ای وجود ندارد</option>}
            {projects.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name} ({p.data_source === 'synthetic' ? 'مصنوعی' : 'واقعی'})
              </option>
            ))}
          </select>
        </div>

        <nav className="flex-1 p-3 space-y-1">
          {navItems.map((item) => (
            <button
              key={item.key}
              onClick={() => setTab(item.key)}
              className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-lg text-sm font-medium transition ${
                tab === item.key
                  ? 'bg-sky-600 text-white shadow-sm'
                  : 'text-slate-300 hover:bg-slate-800 hover:text-white'
              }`}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          ))}
        </nav>
      </aside>

      {/* Main Content */}
      <main className="flex-1 p-6 overflow-y-auto">
        {notice && (
          <div className="mb-4 px-4 py-3 bg-emerald-50 border border-emerald-200 text-emerald-800 rounded-xl text-sm flex justify-between">
            <span>{notice}</span>
            <button onClick={() => setNotice('')} className="font-bold">×</button>
          </div>
        )}
        {error && (
          <div className="mb-4 px-4 py-3 bg-red-50 border border-red-200 text-red-800 rounded-xl text-sm flex items-center justify-between gap-2">
            <span className="flex items-center gap-2"><AlertTriangle size={16} /> {error}</span>
            <button onClick={() => setError('')} className="font-bold">×</button>
          </div>
        )}

        {/* 1. DASHBOARD */}
        {tab === 'dashboard' && (
          <div className="space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="text-2xl font-extrabold text-slate-800">داشبورد پروژه</h2>
                <p className="text-sm text-slate-500 mt-1">
                  نمای کلی وضعیت نیازمندی‌ها، محدودیت‌های فنی، تعامل انسانی و نتایج NSGA-II
                </p>
              </div>
              {currentProject && (
                <span className={`px-3 py-1 rounded-full text-xs font-bold ${
                  currentProject.data_source === 'synthetic'
                    ? 'bg-amber-100 text-amber-800'
                    : 'bg-emerald-100 text-emerald-800'
                }`}>
                  منبع داده: {currentProject.data_source === 'synthetic' ? 'مجموعه داده مصنوعی آزمایشی' : 'پروژه واقعی'}
                </span>
              )}
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="bg-white p-5 rounded-xl border border-slate-200">
                <div className="text-xs text-slate-500">تعداد نیازمندی‌ها</div>
                <div className="text-3xl font-extrabold text-slate-900 mt-1">{requirements.length}</div>
              </div>
              <div className="bg-white p-5 rounded-xl border border-slate-200">
                <div className="text-xs text-slate-500">وابستگی‌های سخت / نرم</div>
                <div className="text-3xl font-extrabold text-indigo-700 mt-1">
                  {graphs?.dependencies.hard.length ?? 0} / {graphs?.dependencies.soft.length ?? 0}
                </div>
              </div>
              <div className="bg-white p-5 rounded-xl border border-slate-200">
                <div className="text-xs text-slate-500">مقایسه‌های زوجی انسانی</div>
                <div className="text-3xl font-extrabold text-teal-700 mt-1">{prefHistory.length}</div>
              </div>
              <div className="bg-white p-5 rounded-xl border border-slate-200">
                <div className="text-xs text-slate-500">بهترین Hypervolume جبهه پارتو</div>
                <div className="text-3xl font-extrabold text-sky-700 mt-1">
                  {activeRun ? activeRun.metrics.hypervolume.toFixed(4) : '—'}
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div className="bg-white p-5 rounded-xl border border-slate-200 space-y-3">
                <h3 className="font-bold text-slate-800">ایجاد پروژه واقعی جدید</h3>
                <div className="flex gap-2">
                  <input
                    className="flex-1 border border-slate-300 rounded-lg px-3 py-2 text-sm"
                    placeholder="نام پروژه نرم‌افزاری..."
                    value={newProjName}
                    onChange={(e) => setNewProjName(e.target.value)}
                  />
                  <button
                    onClick={handleCreateProject}
                    className="bg-sky-600 hover:bg-sky-700 text-white px-4 py-2 rounded-lg text-sm font-medium flex items-center gap-1.5"
                  >
                    <Plus size={16} /> ایجاد
                  </button>
                </div>
              </div>

              <div className="bg-white p-5 rounded-xl border border-slate-200 space-y-3">
                <h3 className="font-bold text-slate-800">تولید مجموعه داده مصنوعی آزمایشی</h3>
                <div className="flex flex-wrap items-center gap-3">
                  <select
                    className="border border-slate-300 rounded-lg px-3 py-2 text-sm"
                    value={synthN}
                    onChange={(e) => setSynthN(Number(e.target.value))}
                  >
                    {[10, 20, 50, 100, 200].map((n) => (
                      <option key={n} value={n}>{n} نیازمندی</option>
                    ))}
                  </select>
                  <input
                    type="number"
                    className="w-28 border border-slate-300 rounded-lg px-3 py-2 text-sm"
                    value={synthSeed}
                    onChange={(e) => setSynthSeed(Number(e.target.value))}
                    placeholder="Seed"
                  />
                  <button
                    onClick={handleCreateSynthetic}
                    disabled={loading}
                    className="bg-amber-600 hover:bg-amber-700 text-white px-4 py-2 rounded-lg text-sm font-medium"
                  >
                    تولید پروژه مصنوعی
                  </button>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* 2. REQUIREMENTS MANAGEMENT */}
        {tab === 'requirements' && (
          <div className="space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-2xl font-extrabold text-slate-800">مدیریت نیازمندی‌ها</h2>
              <label className="bg-slate-800 hover:bg-slate-900 text-white px-4 py-2 rounded-lg text-sm cursor-pointer flex items-center gap-2">
                <Upload size={16} /> ورود از CSV یا Excel
                <input type="file" accept=".csv,.xlsx,.xls" className="hidden" onChange={handleFileUpload} />
              </label>
            </div>

            <form onSubmit={handleAddRequirement} className="bg-white p-5 rounded-xl border border-slate-200 grid grid-cols-1 md:grid-cols-3 gap-3">
              <input className="border rounded-lg px-3 py-2 text-sm" placeholder="شناسه (مثلاً R001)" required value={reqForm.req_id} onChange={(e) => setReqForm({ ...reqForm, req_id: e.target.value })} />
              <input className="border rounded-lg px-3 py-2 text-sm" placeholder="عنوان نیازمندی" required value={reqForm.title} onChange={(e) => setReqForm({ ...reqForm, title: e.target.value })} />
              <select className="border rounded-lg px-3 py-2 text-sm" value={String(reqForm.priority ?? '')} onChange={(e) => setReqForm({ ...reqForm, priority: e.target.value || null })}>
                <option value="High">اولویت بالا (High)</option>
                <option value="Medium">اولویت متوسط (Medium)</option>
                <option value="Low">اولویت پایین (Low)</option>
                <option value="">بدون اولویت اولیه</option>
              </select>
              <input className="border rounded-lg px-3 py-2 text-sm md:col-span-2" placeholder="توضیحات" value={reqForm.description} onChange={(e) => setReqForm({ ...reqForm, description: e.target.value })} />
              <input className="border rounded-lg px-3 py-2 text-sm" placeholder="ذی‌نفع (اختیاری)" value={reqForm.stakeholder ?? ''} onChange={(e) => setReqForm({ ...reqForm, stakeholder: e.target.value || null })} />
              <div className="flex gap-2 md:col-span-2">
                <select className="border rounded-lg px-3 py-2 text-sm flex-1" value={depTarget} onChange={(e) => setDepTarget(e.target.value)}>
                  <option value="">افزودن پیش‌نیاز (وابستگی)...</option>
                  {requirements.map((r) => (
                    <option key={r.req_id} value={r.req_id}>{r.req_id} - {r.title}</option>
                  ))}
                </select>
                <select className="border rounded-lg px-3 py-2 text-sm" value={depType} onChange={(e) => setDepType(e.target.value as 'hard' | 'soft')}>
                  <option value="hard">سخت (Hard)</option>
                  <option value="soft">نرم (Soft)</option>
                </select>
                <button
                  type="button"
                  onClick={() => {
                    if (!depTarget) return;
                    setReqForm({
                      ...reqForm,
                      dependencies: [...reqForm.dependencies, { target_id: depTarget, dep_type: depType, weight: 1.0 }],
                    });
                    setDepTarget('');
                  }}
                  className="bg-slate-200 hover:bg-slate-300 px-3 py-2 rounded-lg text-xs font-bold"
                >
                  افزودن وابستگی
                </button>
              </div>
              <button type="submit" className="bg-sky-600 hover:bg-sky-700 text-white px-4 py-2 rounded-lg text-sm font-bold">
                ثبت نیازمندی
              </button>
            </form>

            <div className="bg-white rounded-xl border border-slate-200 overflow-hidden">
              <div className="p-3 border-b flex items-center gap-3">
                <input
                  className="border rounded-lg px-3 py-1.5 text-sm w-72"
                  placeholder="جست‌وجو بر اساس شناسه یا عنوان..."
                  value={searchQ}
                  onChange={(e) => setSearchQ(e.target.value)}
                />
                <button onClick={() => projectId && refreshProjectData(projectId)} className="text-xs bg-slate-100 px-3 py-1.5 rounded-lg">
                  بروزرسانی
                </button>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-sm text-right">
                  <thead className="bg-slate-100 text-slate-600">
                    <tr>
                      <th className="p-3">شناسه</th>
                      <th className="p-3">عنوان</th>
                      <th className="p-3">اولویت اولیه</th>
                      <th className="p-3">نوع</th>
                      <th className="p-3">وابستگی‌ها</th>
                      <th className="p-3">عملیات</th>
                    </tr>
                  </thead>
                  <tbody>
                    {requirements.map((r) => (
                      <tr key={r.req_id} className="border-t hover:bg-slate-50">
                        <td className="p-3 font-mono font-bold">{r.req_id}</td>
                        <td className="p-3">{r.title}</td>
                        <td className="p-3">{r.priority ?? '—'}</td>
                        <td className="p-3">{r.req_type}</td>
                        <td className="p-3 text-xs">
                          {r.dependencies.length > 0
                            ? r.dependencies.map((d) => `${d.target_id} (${d.dep_type === 'hard' ? 'سخت' : 'نرم'})`).join('، ')
                            : '—'}
                        </td>
                        <td className="p-3">
                          <button
                            onClick={async () => {
                              if (!projectId) return;
                              await api.deleteRequirement(projectId, r.req_id);
                              await refreshProjectData(projectId);
                            }}
                            className="text-red-600 hover:text-red-800"
                          >
                            <Trash2 size={16} />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* 3. PRIORITY & DEPENDENCY GRAPHS */}
        {tab === 'graphs' && graphs && (
          <div className="space-y-6">
            <h2 className="text-2xl font-extrabold text-slate-800">گراف‌های اولویت، وابستگی و ترجیحات انسانی</h2>
            {graphs.hard_cycles.length > 0 && (
              <div className="p-4 bg-red-100 border border-red-300 rounded-xl text-red-900 text-sm font-bold">
                خطای بحرانی چرخه در وابستگی‌های سخت: {graphs.hard_cycles.map((c) => c.join(' ← ')).join(' | ')} — تا رفع چرخه، بهینه‌سازی مجاز نیست.
              </div>
            )}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
              <div className="bg-white p-4 rounded-xl border border-slate-200">
                <h3 className="font-bold text-red-700 mb-3">وابستگی‌های سخت ({graphs.dependencies.hard.length})</h3>
                <ul className="space-y-1.5 text-xs max-h-80 overflow-y-auto">
                  {graphs.dependencies.hard.map((e, idx) => (
                    <li key={idx} className="p-2 bg-red-50 rounded">
                      <span className="font-mono font-bold">{e.prerequisite}</span> ← پیش‌نیاز الزامیِ <span className="font-mono font-bold">{e.dependent}</span>
                    </li>
                  ))}
                </ul>
              </div>
              <div className="bg-white p-4 rounded-xl border border-slate-200">
                <h3 className="font-bold text-amber-700 mb-3">وابستگی‌های نرم ({graphs.dependencies.soft.length})</h3>
                <ul className="space-y-1.5 text-xs max-h-80 overflow-y-auto">
                  {graphs.dependencies.soft.map((e, idx) => (
                    <li key={idx} className="p-2 bg-amber-50 rounded">
                      <span className="font-mono font-bold">{e.prerequisite}</span> ← ترجیح فنیِ <span className="font-mono font-bold">{e.dependent}</span> (وزن: {e.weight})
                    </li>
                  ))}
                </ul>
              </div>
              <div className="bg-white p-4 rounded-xl border border-slate-200">
                <h3 className="font-bold text-teal-700 mb-3">ترجیحات انسانی ({graphs.human_preferences.length})</h3>
                <ul className="space-y-1.5 text-xs max-h-80 overflow-y-auto">
                  {graphs.human_preferences.map((e, idx) => (
                    <li key={idx} className="p-2 bg-teal-50 rounded">
                      <span className="font-mono font-bold">{e.preferred}</span> مهم‌تر از <span className="font-mono font-bold">{e.over}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        )}

        {/* 4. OPTIMIZATION CONTROL & LIVE MONITORING */}
        {tab === 'optimize' && (
          <div className="space-y-6">
            <h2 className="text-2xl font-extrabold text-slate-800">تنظیمات و اجرای بهینه‌سازی چندهدفه (NSGA-II + Deep Crossover)</h2>
            <div className="bg-white p-6 rounded-xl border border-slate-200 grid grid-cols-1 md:grid-cols-3 gap-4">
              <label className="text-sm">
                <span className="block text-slate-600 mb-1">اندازه جمعیت (Population Size)</span>
                <input type="number" className="w-full border rounded-lg px-3 py-2" value={optCfg.pop_size} onChange={(e) => setOptCfg({ ...optCfg, pop_size: Number(e.target.value) })} />
              </label>
              <label className="text-sm">
                <span className="block text-slate-600 mb-1">تعداد نسل‌ها (Generations)</span>
                <input type="number" className="w-full border rounded-lg px-3 py-2" value={optCfg.max_generations} onChange={(e) => setOptCfg({ ...optCfg, max_generations: Number(e.target.value) })} />
              </label>
              <label className="text-sm">
                <span className="block text-slate-600 mb-1">بذر تصادفی (Random Seed)</span>
                <input type="number" className="w-full border rounded-lg px-3 py-2" value={optCfg.seed} onChange={(e) => setOptCfg({ ...optCfg, seed: Number(e.target.value) })} />
              </label>
              <label className="text-sm">
                <span className="block text-slate-600 mb-1">طرح Deep Crossover</span>
                <select className="w-full border rounded-lg px-3 py-2" value={optCfg.deep_crossover_scheme} onChange={(e) => setOptCfg({ ...optCfg, deep_crossover_scheme: e.target.value })}>
                  <option value="standard">استاندارد یک‌مرحله‌ای (Standard)</option>
                  <option value="in_breadth">عرضی (In-Breadth)</option>
                  <option value="in_depth">عمقی (In-Depth)</option>
                  <option value="mbd_fl_fa">MBD: (Fittest Level, Fittest All)</option>
                  <option value="mbd_fl_fl">MBD: (Fittest Level, Fittest Last)</option>
                  <option value="mbd_fhl_fa">MBD: (Fittest Historical Levels, Fittest All)</option>
                </select>
              </label>
              <label className="text-sm">
                <span className="block text-slate-600 mb-1">عملگر پایه تقاطع</span>
                <select className="w-full border rounded-lg px-3 py-2" value={optCfg.base_crossover} onChange={(e) => setOptCfg({ ...optCfg, base_crossover: e.target.value })}>
                  <option value="tonella">Tonella (Cut-Head/Fill-in-Tail)</option>
                  <option value="ox">Order Crossover (OX)</option>
                </select>
              </label>
              <label className="text-sm">
                <span className="block text-slate-600 mb-1">تعداد سطوح عمق (NL) و فرزندان (NC)</span>
                <div className="flex gap-2">
                  <input type="number" min={1} max={6} className="w-1/2 border rounded-lg px-3 py-2" value={optCfg.deep_nl} onChange={(e) => setOptCfg({ ...optCfg, deep_nl: Number(e.target.value) })} title="NL" />
                  <input type="number" min={2} max={12} step={2} className="w-1/2 border rounded-lg px-3 py-2" value={optCfg.deep_nc} onChange={(e) => setOptCfg({ ...optCfg, deep_nc: Number(e.target.value) })} title="NC" />
                </div>
              </label>
              <label className="text-sm">
                <span className="block text-slate-600 mb-1">احتمال تقاطع (Pc)</span>
                <input type="number" step={0.05} min={0} max={1} className="w-full border rounded-lg px-3 py-2" value={optCfg.crossover_prob} onChange={(e) => setOptCfg({ ...optCfg, crossover_prob: Number(e.target.value) })} />
              </label>
              <label className="text-sm">
                <span className="block text-slate-600 mb-1">احتمال جهش (Pm)</span>
                <input type="number" step={0.05} min={0} max={1} className="w-full border rounded-lg px-3 py-2" value={optCfg.mutation_prob} onChange={(e) => setOptCfg({ ...optCfg, mutation_prob: Number(e.target.value) })} />
              </label>
              <label className="text-sm">
                <span className="block text-slate-600 mb-1">بودجه مقایسه‌های انسانی</span>
                <input type="number" min={0} max={100} className="w-full border rounded-lg px-3 py-2" value={optCfg.human_query_budget} onChange={(e) => setOptCfg({ ...optCfg, human_query_budget: Number(e.target.value) })} />
              </label>
            </div>

            <button
              onClick={handleRunOptimization}
              disabled={loading || !projectId}
              className="bg-sky-600 hover:bg-sky-700 disabled:opacity-50 text-white px-6 py-3 rounded-xl font-bold flex items-center gap-2"
            >
              <Play size={18} /> {loading ? 'در حال اجرای NSGA-II...' : 'اجرای بهینه‌سازی چندهدفه'}
            </button>

            {activeRun && (
              <div className="bg-white p-5 rounded-xl border border-slate-200 space-y-4">
                <h3 className="font-bold text-slate-800 flex items-center gap-2">
                  <Activity size={18} /> پایش اجرای اخیر ({activeRun.algorithm_name})
                </h3>
                <div className="grid grid-cols-2 md:grid-cols-6 gap-3 text-center text-xs">
                  <div className="p-3 bg-slate-50 rounded-lg"><div className="text-slate-500">نسل‌ها</div><div className="font-bold text-base">{activeRun.generations_completed}</div></div>
                  <div className="p-3 bg-slate-50 rounded-lg"><div className="text-slate-500">ارزیابی‌ها</div><div className="font-bold text-base">{activeRun.evaluations_used}</div></div>
                  <div className="p-3 bg-slate-50 rounded-lg"><div className="text-slate-500">راه‌حل غیرمغلوب</div><div className="font-bold text-base">{activeRun.metrics.n_pareto}</div></div>
                  <div className="p-3 bg-slate-50 rounded-lg"><div className="text-slate-500">Hypervolume</div><div className="font-bold text-base">{activeRun.metrics.hypervolume.toFixed(4)}</div></div>
                  <div className="p-3 bg-slate-50 rounded-lg"><div className="text-slate-500">مقایسه انسانی</div><div className="font-bold text-base">{activeRun.human_comparisons}</div></div>
                  <div className="p-3 bg-slate-50 rounded-lg"><div className="text-slate-500">زمان اجرا</div><div className="font-bold text-base">{activeRun.elapsed_seconds.toFixed(2)}s</div></div>
                </div>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={activeRun.telemetry}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="generation" />
                      <YAxis />
                      <Tooltip />
                      <Legend />
                      <Line type="monotone" dataKey="hypervolume" name="Hypervolume" stroke="#0284c7" strokeWidth={2.5} dot={false} />
                      <Line type="monotone" dataKey="diversity" name="تنوع جمعیت" stroke="#d97706" strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}
          </div>
        )}

        {/* 5. INTERACTIVE PAIRWISE COMPARISON */}
        {tab === 'interactive' && (
          <div className="space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-2xl font-extrabold text-slate-800">مقایسه زوجی تعاملی با تصمیم‌گیرنده</h2>
              <button onClick={handleLoadNextPairs} className="bg-teal-600 hover:bg-teal-700 text-white px-4 py-2 rounded-lg text-sm font-bold">
                استخراج هوشمند زوج‌های مبهم از جبهه پارتو
              </button>
            </div>

            {pairCandidates.length === 0 ? (
              <div className="bg-white p-8 rounded-xl border text-center text-slate-500 text-sm">
                برای دریافت هوشمند زوج‌های دارای بیشترین اختلاف‌نظر در جبهه پارتو، ابتدا یک دور بهینه‌سازی اجرا کرده و سپس دکمه بالا را بزنید.
              </div>
            ) : (
              <div className="bg-white p-6 rounded-xl border border-slate-200 space-y-5">
                <div className="text-xs text-slate-500 flex flex-wrap gap-4">
                  <span>آنتروپی جفتی: <b>{pairCandidates[0].entropy.toFixed(3)}</b></span>
                  <span>اختلاف ترتیب در جبهه پارتو: <b>{(pairCandidates[0].ordering_disagreement * 100).toFixed(1)}%</b></span>
                  <span>بهره اطلاعاتی: <b>{pairCandidates[0].information_gain.toFixed(3)}</b></span>
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {[pairCandidates[0].req_a, pairCandidates[0].req_b].map((r, idx) => (
                    <div key={r.req_id} className="p-4 rounded-xl border-2 border-slate-200 bg-slate-50 space-y-2">
                      <div className="flex justify-between items-center">
                        <span className="font-mono font-extrabold text-sky-700">{r.req_id}</span>
                        <span className="text-xs bg-white px-2 py-0.5 rounded border">اولویت اولیه: {r.priority ?? 'نامشخص'}</span>
                      </div>
                      <h4 className="font-bold text-slate-900">{r.title}</h4>
                      <p className="text-xs text-slate-600">{r.description || 'بدون توضیحات'}</p>
                      <div className="text-xs text-slate-500">
                        وابستگی‌ها: {r.dependencies.map((d) => `${d.target_id} (${d.dep_type})`).join('، ') || 'ندارد'}
                      </div>
                      <button
                        onClick={() =>
                          handleAnswerComparison(
                            pairCandidates[0].req_a.req_id,
                            pairCandidates[0].req_b.req_id,
                            idx === 0 ? 'A_PREFERRED' : 'B_PREFERRED'
                          )
                        }
                        className="w-full mt-2 bg-sky-600 hover:bg-sky-700 text-white py-2 rounded-lg text-sm font-bold"
                      >
                        نیازمندی {r.req_id} مهم‌تر است
                      </button>
                    </div>
                  ))}
                </div>
                <button
                  onClick={() =>
                    handleAnswerComparison(pairCandidates[0].req_a.req_id, pairCandidates[0].req_b.req_id, 'INSUFFICIENT_INFO')
                  }
                  className="w-full bg-slate-200 hover:bg-slate-300 text-slate-800 py-2 rounded-lg text-sm font-medium"
                >
                  اطلاعات کافی ندارم (رد کردن این زوج)
                </button>
              </div>
            )}
          </div>
        )}

        {/* 6. PARETO FRONT VISUALIZATION (2D + 3D) */}
        {tab === 'pareto' && activeRun && (
          <div className="space-y-6">
            <h2 className="text-2xl font-extrabold text-slate-800">تحلیل و مصورسازی جبهه پارتو</h2>
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <Pareto3DPlot
                solutions={activeRun.pareto_front}
                selectedIndex={selectedSolIdx}
                kneeIndex={activeRun.metrics.knee_index}
                onSelect={setSelectedSolIdx}
              />
              <div className="bg-white p-4 rounded-xl border border-slate-200">
                <h3 className="font-bold text-slate-800 mb-3">نمودار دوبعدی (f1 اولویت در برابر f2 وابستگی نرم)</h3>
                <div className="h-80">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis type="number" dataKey="f1" name="f1 اولویت" domain={['auto', 'auto']} />
                      <YAxis type="number" dataKey="f2" name="f2 وابستگی نرم" domain={['auto', 'auto']} />
                      <ZAxis type="number" dataKey="f3" range={[50, 180]} name="f3 ترجیح انسان" />
                      <Tooltip cursor={{ strokeDasharray: '3 3' }} />
                      <Scatter
                        name="راه‌حل‌های غیرمغلوب"
                        data={activeRun.pareto_front.map((s) => ({
                          index: s.index,
                          f1: s.objectives[0],
                          f2: s.objectives[1],
                          f3: s.objectives[2],
                        }))}
                        fill="#2563eb"
                        onClick={(d: any) => typeof d?.index === 'number' && setSelectedSolIdx(d.index)}
                      />
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* 7. FINAL PRIORITIZATION & EXPORT */}
        {tab === 'final' && activeRun && selectedSolution && (
          <div className="space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-2xl font-extrabold text-slate-800">جدول اولویت‌بندی نهایی (راه‌حل #{selectedSolIdx + 1})</h2>
                <p className="text-xs text-slate-500 mt-1">
                  f1={selectedSolution.objectives[0].toFixed(4)} | f2={selectedSolution.objectives[1].toFixed(4)} | f3={selectedSolution.objectives[2].toFixed(4)} | نقض قید سخت: {selectedSolution.hard_violations}
                </p>
              </div>
              <div className="flex gap-2">
                {(['csv', 'xlsx', 'pdf'] as const).map((fmt) => (
                  <a
                    key={fmt}
                    href={api.exportUrl(projectId!, activeRun.run_id, selectedSolIdx, fmt)}
                    className="bg-slate-800 hover:bg-slate-900 text-white px-3.5 py-2 rounded-lg text-xs font-bold flex items-center gap-1.5"
                  >
                    <Download size={14} /> خروجی {fmt.toUpperCase()}
                  </a>
                ))}
              </div>
            </div>

            <div className="bg-white rounded-xl border border-slate-200 overflow-x-auto">
              <table className="w-full text-sm text-right">
                <thead className="bg-slate-100 text-slate-600">
                  <tr>
                    <th className="p-3">رتبه</th>
                    <th className="p-3">شناسه</th>
                    <th className="p-3">عنوان</th>
                    <th className="p-3">اولویت اولیه</th>
                    <th className="p-3">وابستگی‌ها</th>
                  </tr>
                </thead>
                <tbody>
                  {selectedSolution.order.map((rid, idx) => {
                    const r = reqMap.get(rid);
                    return (
                      <tr key={rid} className="border-t hover:bg-slate-50">
                        <td className="p-3 font-extrabold text-sky-700">{idx + 1}</td>
                        <td className="p-3 font-mono font-bold">{rid}</td>
                        <td className="p-3">{r?.title ?? rid}</td>
                        <td className="p-3">{r?.priority ?? '—'}</td>
                        <td className="p-3 text-xs">
                          {r?.dependencies.map((d) => `${d.target_id} (${d.dep_type})`).join('، ') || '—'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* 8. EXPERIMENT RESULTS */}
        {tab === 'experiments' && (
          <div className="space-y-6">
            <h2 className="text-2xl font-extrabold text-slate-800">نتایج تجربی و آماری پژوهش (داده‌های مصنوعی کنترل‌شده)</h2>
            {expResults.map((exp) => {
              const hvStats = exp.stats?.hypervolume;
              if (!hvStats) return null;
              const chartData = Object.entries(hvStats.descriptive as Record<string, any>).map(([alg, s]) => ({
                algorithm: alg,
                meanHV: Number(s.mean.toFixed(4)),
              }));
              return (
                <div key={exp.filename} className="bg-white p-5 rounded-xl border border-slate-200 space-y-4">
                  <div className="flex justify-between items-center">
                    <h3 className="font-bold text-slate-800 font-mono text-sm">{exp.filename}</h3>
                    <span className="text-xs bg-sky-100 text-sky-800 px-2.5 py-1 rounded-full">
                      Friedman p = {hvStats.friedman?.p_value?.toExponential(2)} | برتر: {hvStats.control_algorithm}
                    </span>
                  </div>
                  <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={chartData}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="algorithm" tick={{ fontSize: 10 }} />
                        <YAxis domain={[0.4, 0.7]} />
                        <Tooltip />
                        <Bar dataKey="meanHV" name="میانگین Hypervolume" fill="#0284c7" radius={[6, 6, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </main>
    </div>
  );
}
