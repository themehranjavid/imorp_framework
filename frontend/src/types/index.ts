export interface DependencySpec {
  target_id: string;
  dep_type: 'hard' | 'soft';
  weight: number;
}

export interface Requirement {
  req_id: string;
  title: string;
  description: string;
  priority: string | number | null;
  req_type: string;
  estimated_effort?: number | null;
  business_value?: number | null;
  dependencies: DependencySpec[];
  stakeholder?: string | null;
  metadata?: Record<string, unknown>;
}

export interface ProjectSummary {
  id: number;
  name: string;
  description: string;
  data_source: 'real' | 'synthetic';
  n_requirements: number;
  n_preferences: number;
  n_runs: number;
  created_at: string;
}

export interface ParetoSolution {
  index: number;
  objectives: [number, number, number];
  raw_objectives: [number, number, number];
  hard_violations: number;
  rank: number;
  crowding_distance: number | null;
  order: string[];
}

export interface TelemetryPoint {
  generation: number;
  evaluations: number;
  pop_size: number;
  n_non_dominated: number;
  hypervolume: number;
  best_f1: number;
  best_f2: number;
  best_f3: number;
  diversity: number;
  feasibility_rate: number;
  human_comparisons: number;
  elapsed_seconds: number;
}

export interface OptimizationRun {
  run_id: number;
  algorithm_name: string;
  config?: Record<string, unknown>;
  metrics: {
    hypervolume: number;
    spacing: number;
    n_pareto: number;
    feasibility_rate: number;
    knee_index: number;
  };
  pareto_front: ParetoSolution[];
  telemetry: TelemetryPoint[];
  evaluations_used: number;
  generations_completed: number;
  human_comparisons: number;
  elapsed_seconds: number;
  stop_reason?: string;
}

export interface PairCandidate {
  req_a: Requirement;
  req_b: Requirement;
  p_a_before_b: number;
  p_b_before_a: number;
  ordering_disagreement: number;
  entropy: number;
  information_gain: number;
}

export interface GraphData {
  nodes: { id: string; title: string; priority: string | null }[];
  priority_edges: { source: string; target: string; weight: number }[];
  dependencies: {
    hard: { prerequisite: string; dependent: string; weight: number }[];
    soft: { prerequisite: string; dependent: string; weight: number }[];
  };
  human_preferences: { preferred: string; over: string; confidence: number; timestamp: string }[];
  hard_cycles: string[][];
  soft_cycles: string[][];
  human_conflicts: string[][];
  can_optimize: boolean;
}
