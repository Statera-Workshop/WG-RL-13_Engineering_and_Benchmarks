Volume_10_Reinforcement_Learning_v3.md
# Redesign notes (v3, 2026-12-01)
# - Same depth as v2 (Chapter / Section / Subsection). No new level was added.
# - Every [w/Code] item names its model IDs (RL_모델리스트.xlsx) and its working-group repository (WG-RL-xx).
#   One model = one repository = one primary section. Cross-references are written as "see ...".
# - Code convention for the whole series: one self-contained file per (algorithm, environment),
#   code order = pseudocode order, `# [PC] <pseudocode line>` comments, pseudocode without line numbers.
# - Environment policy is fixed once in Chapter_08 (08_03) and reused by Volume_30.
# - Added vs v2: Expected SARSA, Dyna-Q+, Prioritized Sweeping, Gradient Bandit, Table Q-learning
#   (discretized states), Iterative Policy Evaluation as its own code item.
# - Target length: ~820-880 pages (10 chapters). Page estimate per chapter in [square brackets].
# - No deep networks appear until Chapter_06; this volume stays "classical" until the bridge chapter.

└── Volume_10_Reinforcement_Learning/   # GitHub: 01_Vol_10_Reinforcement_Learning

    ├── Chapter_01_Multi_Armed_Bandits_and_Exploration_Basics/            # [~75p]  repo: WG-RL-01
    │   ├── 01_00_Introduction_to_Sequential_Decision_Making/
    │   ├── 01_01_The_Bandit_Problem/
    │   │   ├── Reward_Distributions/
    │   │   ├── Regret_Definition/
    │   │   └── The_10_Armed_Testbed [w/Code]/
    │   ├── 01_02_Greedy_and_Epsilon_Greedy [w/Code]/                     # C01
    │   ├── 01_03_Softmax_Boltzmann_and_Gradient_Bandits [w/Code]/        # C05, C03
    │   ├── 01_04_Upper_Confidence_Bound_UCB [w/Code]/                    # C02
    │   ├── 01_05_Thompson_Sampling [w/Code]/                             # C06
    │   ├── 01_06_Brute_Force_Search_and_Its_Limits [w/Code]/             # C04 (FrozenLake)
    │   └── 01_07_From_Bandits_to_Full_MDPs/
    │       └── Policy_Selection_as_a_Bandit_on_FrozenLake [w/Code]/      # C01, C02 (FrozenLake variant)
    │
    ├── Chapter_02_MDP_and_Bellman_Equation/                              # [~70p]  repo: WG-RL-01
    │   ├── 02_00_Markov_Property/
    │   ├── 02_01_MDP_Definition/
    │   │   ├── States_Actions_Rewards/
    │   │   ├── Transition_Probability/
    │   │   └── MDP_Modeling [w/Code]/                                    # FrozenLake env.unwrapped.P
    │   ├── 02_02_Value_Function/
    │   │   ├── State_Value/
    │   │   └── Action_Value/
    │   ├── 02_03_Bellman_Equation/
    │   │   ├── Expectation_Form/
    │   │   ├── Optimality_Form/
    │   │   └── Bellman_Code [w/Code]/
    │   ├── 02_04_Gridworld_Example [w/Code]/                             # FrozenLake 4x4 / 8x8 (is_slippery=False)
    │   └── 02_05_MDP_in_Real_Systems/
    │
    ├── Chapter_03_Dynamic_Programming/                                   # [~65p]  repo: WG-RL-01
    │   ├── 03_00_Model_Based_Planning_Overview/
    │   ├── 03_01_Policy_Evaluation [w/Code]/                             # D15
    │   ├── 03_02_Policy_Iteration [w/Code]/                              # D01
    │   ├── 03_03_Value_Iteration [w/Code]/                               # D02
    │   ├── 03_04_Policy_vs_Value_Iteration_Comparison [w/Code]/          # D01 vs D02; optimal V* = reference for Ch04-05 gate checks
    │   └── 03_05_Limits_of_Exact_DP_and_the_Need_for_Sampling/
    │
    ├── Chapter_04_Monte_Carlo_Methods/                                   # [~55p]  repo: WG-RL-01
    │   ├── 04_00_Learning_from_Sampled_Episodes/
    │   ├── 04_01_Monte_Carlo_Prediction [w/Code]/                        # D03
    │   ├── 04_02_Monte_Carlo_Control [w/Code]/                           # D05
    │   ├── 04_03_On_Policy_vs_Off_Policy_MC/
    │   └── 04_04_Variance_and_Sample_Efficiency/
    │
    ├── Chapter_05_Temporal_Difference_Learning/                          # [~140p]  repo: WG-RL-01  <- largest chapter
    │   ├── 05_00_TD_vs_MC_vs_DP/
    │   ├── 05_01_TD_Prediction [w/Code]/                                 # D04
    │   ├── 05_02_SARSA_On_Policy_TD_Control [w/Code]/                    # D06
    │   ├── 05_03_SARSA_Lambda_and_Eligibility_Traces [w/Code]/           # D09
    │   ├── 05_04_N_Step_SARSA [w/Code]/                                  # D10
    │   ├── 05_05_Q_Learning_Off_Policy_TD_Control [w/Code]/              # D07
    │   │   ├── Q_Table_on_FrozenLake_4x4_and_8x8 [w/Code]/               # D07
    │   │   └── Expected_SARSA [w/Code]/                                  # D08
    │   ├── 05_06_N_Step_Q_Learning [w/Code]/                             # D16
    │   ├── 05_07_Dyna_Q_Integrating_Planning_and_Learning [w/Code]/      # D11
    │   │   ├── Dyna_Q_Plus [w/Code]/                                     # D12
    │   │   └── Prioritized_Sweeping [w/Code]/                            # D13
    │   └── 05_08_On_Policy_vs_Off_Policy_Deep_Dive/
    │
    ├── Chapter_06_From_Tables_to_Function_Approximation/                 # [~85p]  repo: WG-RL-02  <- bridge chapter to Volume_30
    │   ├── 06_00_Why_Tables_Break_Down/
    │   ├── 06_01_Linear_Function_Approximation [w/Code]/                 # D17 (MountainCar, CartPole)
    │   ├── 06_02_Tile_Coding_and_Feature_Construction/
    │   │   ├── State_Discretization_Table_Q_Learning [w/Code]/           # D14 (CartPole, Acrobot, MountainCar, MountainCarCont, Pendulum, Taxi)
    │   │   └── Tile_Coding [w/Code]/                                     # D17 features
    │   ├── 06_03_Convergence_Issues_The_Deadly_Triad/
    │   ├── 06_04_First_Neural_Value_Functions_SARSA_Network_and_Q_Network [w/Code]/   # E01, E02 (FrozenLake, MountainCar, CartPole)
    │   └── 06_05_Bridge_to_Deep_Reinforcement_Learning_Volume_30/
    │
    ├── Chapter_07_Model_Based_RL_Foundations/                            # [~70p]  repo: WG-RL-02
    │   ├── 07_00_Model_Based_vs_Model_Free/
    │   ├── 07_01_Environment_Modeling [w/Code]/                          # W00 (InvertedPendulum), W01 (HalfCheetah)
    │   │   └── Multi_Step_Prediction_and_Compounding_Error [w/Code]/     # W02
    │   ├── 07_02_Planning_with_Models_MPC [w/Code]/                      # W03 (CartPole, HalfCheetah)
    │   ├── 07_03_Dyna_Framework_Revisited [w/Code]/                      # see 05_07 (D11-D13)
    │   ├── 07_04_Introduction_to_World_Models/                           # continues in Volume_30 Chapter_04
    │   └── 07_05_Model_Based_RL_in_Robotics/
    │
    ├── Chapter_08_RL_Engineering_Foundations/                            # [~95p]  repo: WG-RL-13  <- framework & environment policy lives here, once
    │   ├── 08_00_RL_System_Architecture/
    │   ├── 08_01_Choosing_a_Framework_PyTorch_TensorFlow_JAX/
    │   │   # Policy set here for the whole series: PyTorch = primary implementation track;
    │   │   # TensorFlow/JAX shown only where a framework-specific concept is being taught.
    │   ├── 08_02_A_Common_Agent_Core_Base_Classes_for_Reuse [w/Code]/
    │   │   ├── Single_File_per_Algorithm_and_Environment [w/Code]/       # generator: shared code blocks -> one standalone file
    │   │   └── Pseudocode_Conventions_and_Code_Alignment/                # plain pseudocode, `# [PC]` comments, ◀ = changed line
    │   ├── 08_03_Choosing_Benchmark_Environments_Gymnasium_Strategy/
    │   │   # Policy set here for the whole series:
    │   │   #   FrozenLake 4x4/8x8 (is_slippery=False)  tabular and simple models
    │   │   #   MountainCar-Discrete                    sparse reward / exploration, discrete actions
    │   │   #   MountainCar-Continuous                  continuous control
    │   │   #   CartPole                                discrete, low-dim; world-model sanity check
    │   │   #   MuJoCo InvertedPendulum / HalfCheetah   continuous control at scale, world models
    │   │   #   Breakout                                discrete, image input (world models, JEPA)
    │   │   #   MPE2 simple_spread                      multi-agent
    │   │   # All later chapters reuse these; exceptions are named in the chapter that needs them.
    │   ├── 08_04_Experience_Buffer [w/Code]/
    │   ├── 08_05_Training_Loop_Design [w/Code]/
    │   │   ├── Terminated_vs_Truncated [w/Code]/                         # bootstrap on time-limit truncation
    │   │   └── Convergence_Judgment_and_Evaluation [w/Code]/             # 100-episode moving average vs reward_threshold
    │   └── 08_06_Reproducibility_Seeding_and_Debugging/
    │       └── Experiment_Queue_and_Result_Tables [w/Code]/
    │
    ├── Chapter_09_Real_World_RL_Applications/                            # [~75p]
    │   ├── 09_00_Industrial_RL/
    │   ├── 09_01_Robotics_Control [w/Code]/
    │   ├── 09_02_Autonomous_Driving/
    │   ├── 09_03_Recommendation_Systems/
    │   ├── 09_04_Game_AI/
    │   ├── 09_05_Edge_AI_RL/
    │   └── 09_06_GPR_Robot_Application [w/Code]/
    │
    └── Chapter_10_End_to_End_RL_Project_and_Summary/                     # [~90p]
        ├── 10_00_Project_Overview/
        ├── 10_01_Environment_Setup [w/Code]/
        ├── 10_02_Model_Selection [w/Code]/
        ├── 10_03_Training [w/Code]/
        ├── 10_04_Evaluation [w/Code]/
        ├── 10_05_Visualization [w/Code]/
        ├── 10_06_Deployment [w/Code]/
        ├── 10_07_Key_Takeaways/
        └── 10_08_Exercises_and_Further_Projects/

# Estimated total: ~820 pages (10 chapters)
# Models in this volume: 29 (C01-C06, D01-D17, E01-E02, W00-W03) -> repositories WG-RL-01 (21), WG-RL-02 (8)
