Volume_30_Deep_Reinforcement_Learning_v3.md
# Redesign notes (v3, 2026-12-01)
# - Same depth as v2 (Chapter / Section / Subsection). No new level was added; new material enters as
#   sections or subsections only.
# - Every [w/Code] item names its model IDs (RL_모델리스트.xlsx) and its working-group repository (WG-RL-xx).
#   One model = one repository = one primary section. Cross-references are written as "see ...".
# - Rainbow-style DQN variants (Double/Dueling/PER/Noisy/C51/n-step) are composable components on one base DQN;
#   each published file still contains only the components its algorithm uses (generated single files).
# - Advanced Topics (WikiDocs Part U) are placed without a new level:
#     Memory and Attention              -> Chapter_07, section 07_06
#     Transfer Learning in RL           -> Chapter_09, section 09_08
#     Multi-Task Deep RL                -> Chapter_09, section 09_09
#     Challenges / Explainable DRL      -> Chapter_09, section 09_10
#     Abstractions of General RL        -> Chapter_09, section 09_11
#     Nonparametric General RL          -> Chapter_09, section 09_12
# - Framework and environment decisions are not repeated here: see Volume_10, Chapter_08 (08_01, 08_03).
# - Target length: ~1,520-1,600 pages (11 chapters). Page estimate per chapter in [square brackets].

└── Volume_30_Deep_Reinforcement_Learning/   # GitHub: 01_Vol_30_Deep_Reinforcement_Learning

    ├── Chapter_01_Deep_Value_Based_Methods/                              # [~185p]  repo: WG-RL-03
    │   ├── 01_00_From_Q_Tables_to_Q_Networks/                            # see Volume_10 06_04 (E01, E02)
    │   ├── 01_01_Deep_Q_Network_DQN [w/Code]/
    │   │   ├── Network_Architecture/
    │   │   ├── Experience_Replay [w/Code]/                               # E03 DQN NIPS2013
    │   │   └── Target_Network [w/Code]/                                  # E04 DQN Nature2015
    │   ├── 01_02_Training_Stability_and_Common_Failure_Modes/
    │   ├── 01_03_Double_DQN [w/Code]/                                    # E05
    │   ├── 01_04_Dueling_DQN [w/Code]/                                   # E06
    │   ├── 01_05_Prioritized_Experience_Replay [w/Code]/                 # E07
    │   ├── 01_06_Noisy_Networks_for_Exploration [w/Code]/                # E09
    │   ├── 01_07_Distributional_RL_C51_QR_DQN_IQN_FQF [w/Code]/
    │   │   ├── C51_Categorical_DQN [w/Code]/                             # E10
    │   │   ├── QR_DQN [w/Code]/                                          # E11
    │   │   ├── IQN [w/Code]/                                             # E12
    │   │   └── FQF [w/Code]/                                             # E13
    │   ├── 01_08_Multi_Step_N_Step_Learning [w/Code]/                    # E08
    │   ├── 01_09_Rainbow_Combining_Improvements [w/Code]/
    │   │   ├── DQN_with_N_Step_and_PER [w/Code]/                         # E15
    │   │   └── Rainbow [w/Code]/                                         # E14
    │   ├── 01_10_Deep_SARSA_and_On_Policy_Value_Networks/                # see Volume_10 06_04 (E02)
    │   └── 01_11_Applications_Discrete_Control_and_Classic_Games/
    │
    ├── Chapter_02_Policy_Gradient_and_PPO/                                # [~165p]  repo: WG-RL-04
    │   ├── 02_00_Overview/
    │   ├── 02_01_Policy_Gradient_Theory_and_REINFORCE [w/Code]/          # F01
    │   ├── 02_02_Variance_Reduction_and_Baselines [w/Code]/
    │   │   └── One_Step_Actor_Critic [w/Code]/                           # F02
    │   ├── 02_03_Actor_Critic_A2C [w/Code]/                              # F03
    │   ├── 02_04_Asynchronous_Advantage_Actor_Critic_A3C [w/Code]/       # F04
    │   ├── 02_05_Trust_Region_Policy_Optimization_TRPO [w/Code]/
    │   │   ├── Natural_Policy_Gradient_TNPG [w/Code]/                    # F06
    │   │   └── TRPO [w/Code]/                                            # F07
    │   ├── 02_06_Proximal_Policy_Optimization_PPO [w/Code]/
    │   │   ├── Clipped_Objective/
    │   │   ├── Generalized_Advantage_Estimation_GAE [w/Code]/            # F05
    │   │   └── Training_Loop [w/Code]/                                   # F08
    │   ├── 02_07_Exploration_Bonuses_for_PPO_ICM_and_RND [w/Code]/
    │   │   ├── ICM_PPO [w/Code]/                                         # G01
    │   │   └── PPO_RND [w/Code]/                                         # G02
    │   ├── 02_08_Continuous_Action_Spaces_for_Policy_Gradient/
    │   └── 02_09_Applications_Robotics_and_Control_Systems/
    │
    ├── Chapter_03_Deterministic_and_Continuous_Control/                   # [~135p]  repo: WG-RL-05
    │   ├── 03_00_The_Continuous_Control_Problem/
    │   ├── 03_01_Deep_Deterministic_Policy_Gradient_DDPG [w/Code]/       # F09
    │   ├── 03_02_Twin_Delayed_DDPG_TD3 [w/Code]/                         # F10
    │   ├── 03_03_Soft_Actor_Critic_SAC [w/Code]/
    │   │   ├── Entropy_Maximization/
    │   │   ├── Temperature_Parameter/
    │   │   ├── Stability_Advantages/
    │   │   ├── SAC_2018_with_Value_Network [w/Code]/                     # F11
    │   │   └── SAC_2019_with_Automatic_Temperature [w/Code]/             # F12
    │   ├── 03_04_Exploration_in_Continuous_Spaces/
    │   ├── 03_05_Sample_Efficiency_Techniques/
    │   │   ├── DDPG_with_PER [w/Code]/                                   # F13
    │   │   ├── DDPG_with_N_Step [w/Code]/                                # F14
    │   │   └── DDPG_with_PER_and_N_Step [w/Code]/                        # F15
    │   └── 03_06_Applications_Robotics_Driving_Industrial_Optimization/
    │
    ├── Chapter_04_Model_Based_Deep_RL/                                    # [~170p]  repo: WG-RL-06
    │   ├── 04_00_Overview/                                               # starts from Volume_10 Chapter_07 (W00-W03)
    │   ├── 04_01_Model_Based_vs_Model_Free_Revisited/
    │   ├── 04_02_World_Models [w/Code]/
    │   │   ├── Latent_Representation_Autoencoder [w/Code]/               # W04
    │   │   ├── Latent_Dynamics [w/Code]/                                 # W05
    │   │   └── Planning_in_Latent_Space/
    │   ├── 04_03_Model_Learning/
    │   │   ├── Dynamics_Model/
    │   │   ├── Reward_Model/
    │   │   └── Recurrent_State_Space_Model_RSSM [w/Code]/                # W06
    │   ├── 04_04_Planning_Methods/
    │   │   ├── MPC/                                                      # see Volume_10 07_02 (W03)
    │   │   ├── CEM_PlaNet [w/Code]/                                      # W07
    │   │   └── Tree_Search_and_MuZero_Style_Planning [w/Code]/           # M08
    │   ├── 04_05_Dreamer_Learning_Behaviors_in_Imagination [w/Code]/
    │   │   ├── Dreamer_V1 [w/Code]/                                      # W08 (CartPole, HalfCheetah, Breakout)
    │   │   ├── Dreamer_V2 [w/Code]/                                      # W09
    │   │   └── Dreamer_V3 [w/Code]/                                      # W10
    │   ├── 04_06_Self_Supervised_Latent_Representations_JEPA [w/Code]/
    │   │   ├── AutoEncoder_and_Masked_AutoEncoder [w/Code]/              # R01, R02
    │   │   ├── I_JEPA [w/Code]/                                          # R03
    │   │   ├── Temporal_JEPA [w/Code]/                                   # R04
    │   │   ├── Action_Conditioned_JEPA [w/Code]/                         # R05
    │   │   ├── Multi_Horizon_JEPA [w/Code]/                              # R06
    │   │   └── V_JEPA [w/Code]/                                          # R07
    │   ├── 04_07_Hybrid_Model_Based_Model_Free_Methods/
    │   ├── 04_08_Sample_Efficiency_Improvements/
    │   └── 04_09_Applications_Robotics_Simulation_Digital_Twin/
    │
    ├── Chapter_05_Multi_Agent_RL/                                         # [~115p]  repo: WG-RL-07  (MPE2 simple_spread)
    │   ├── 05_00_Overview/
    │   ├── 05_01_Multi_Agent_Problem_Setting/
    │   ├── 05_02_Cooperative_vs_Competitive_Settings/
    │   ├── 05_03_MADDPG [w/Code]/
    │   │   ├── MA_DDPG [w/Code]/                                         # N03
    │   │   ├── MA_TD3 [w/Code]/                                          # N07
    │   │   └── MA_SAC [w/Code]/                                          # N05
    │   ├── 05_04_Value_Decomposition_VDN_and_QMIX [w/Code]/
    │   │   ├── Independent_Q_Learning [w/Code]/                          # N09
    │   │   ├── MA_DQN [w/Code]/                                          # N02
    │   │   ├── VDN [w/Code]/                                             # N10
    │   │   └── QMIX [w/Code]/                                            # N11
    │   ├── 05_05_Multi_Agent_PPO_MAPPO_and_MAACKTR [w/Code]/
    │   │   ├── MA_A2C [w/Code]/                                          # N01
    │   │   ├── MA_PPO [w/Code]/                                          # N04
    │   │   ├── MA_TRPO [w/Code]/                                         # N06
    │   │   └── MAACKTR [w/Code]/                                         # N08
    │   ├── 05_06_Communication_Learning/
    │   ├── 05_07_Game_Theory_Connections/
    │   ├── 05_08_Scalability_Issues/
    │   └── 05_09_Applications_Swarms_Traffic_Resource_Allocation/
    │
    ├── Chapter_06_Imitation_Learning_and_Offline_RL/                      # [~185p]  repos: WG-RL-08 (06_00-06_06), WG-RL-09 (06_07-06_09)
    │   ├── 06_00_Learning_Without_an_Explicit_Reward_Signal/
    │   ├── 06_01_Behavioral_Cloning [w/Code]/                            # H01
    │   ├── 06_02_DAgger_and_Interactive_Imitation [w/Code]/              # H04
    │   ├── 06_03_Inverse_Reinforcement_Learning_Foundations [w/Code]/
    │   │   ├── MaxEnt_IRL [w/Code]/                                      # H05 (FrozenLake)
    │   │   ├── MCE_IRL [w/Code]/                                         # H06
    │   │   └── RelEnt_IRL [w/Code]/                                      # H07
    │   ├── 06_04_Adversarial_Imitation_GAIL_AIRL_VAIL [w/Code]/
    │   │   ├── GAIL [w/Code]/                                            # H08
    │   │   ├── AIRL [w/Code]/                                            # H09
    │   │   ├── EAIRL [w/Code]/                                           # H10
    │   │   ├── VAIL [w/Code]/                                            # H11
    │   │   ├── VAIRL [w/Code]/                                           # H12
    │   │   └── SQIL [w/Code]/                                            # H13
    │   ├── 06_05_Goal_Conditioned_Imitation_GCIL [w/Code]/               # H18
    │   ├── 06_06_Learning_from_Demonstrations [w/Code]/
    │   │   ├── BC_with_Q_Filter_DDPG [w/Code]/                           # H02
    │   │   ├── BC_with_TD3 [w/Code]/                                     # H03
    │   │   ├── DQfD [w/Code]/                                            # H16
    │   │   ├── RainbowfD [w/Code]/                                       # H17
    │   │   ├── DDPGfD [w/Code]/                                          # H14
    │   │   └── TD3fD [w/Code]/                                           # H15
    │   ├── 06_07_Offline_RL_Foundations/
    │   │   └── Building_Offline_Datasets [w/Code]/                       # random / rule / trained-policy mixtures
    │   ├── 06_08_Model_Free_Offline_RL [w/Code]/
    │   │   ├── BCQ_and_Discrete_BCQ [w/Code]/                            # J01, J02
    │   │   ├── Conservative_Q_Learning_CQL [w/Code]/                     # J03
    │   │   ├── Critic_Regularized_Regression_CRR [w/Code]/               # J04
    │   │   ├── EDAC [w/Code]/                                            # J05
    │   │   ├── MCQ [w/Code]/                                             # J06
    │   │   ├── PLAS [w/Code]/                                            # J07
    │   │   ├── PRDC [w/Code]/                                            # J08
    │   │   └── Implicit_Q_Learning_IQL [w/Code]/                         # J09
    │   ├── 06_09_Model_Based_Offline_RL [w/Code]/
    │   │   ├── BREMEN [w/Code]/                                          # K01
    │   │   ├── COMBO [w/Code]/                                           # K02
    │   │   ├── MAPLE [w/Code]/                                           # K03
    │   │   ├── MOBILE [w/Code]/                                          # K04
    │   │   ├── MOOSE [w/Code]/                                           # K05
    │   │   ├── MOPO [w/Code]/                                            # K06
    │   │   ├── RAMBO [w/Code]/                                           # K07
    │   │   └── LQR_FLM [w/Code]/                                         # K08
    │   └── 06_10_Applications_Learning_from_Demonstrations/
    │
    ├── Chapter_07_Partial_Observability_and_Memory/                       # [~130p]  repo: WG-RL-10
    │   ├── 07_00_Why_MDPs_Are_Not_Enough_POMDPs/
    │   ├── 07_01_Recurrent_Value_Functions_DRQN [w/Code]/
    │   │   ├── POMDP_DQN_Baseline [w/Code]/                              # L01 (velocity hidden)
    │   │   ├── DRQN [w/Code]/                                            # L02
    │   │   ├── DRQN_Frame_Stack [w/Code]/                                # L03
    │   │   └── DRQN_Stored_State [w/Code]/                               # L04
    │   ├── 07_02_Distributed_Recurrent_Replay_R2D2_and_R2D3 [w/Code]/    # L05, M05
    │   ├── 07_03_Combining_Recurrence_and_Distributed_Actors_IMPALA_Plus_RNN [w/Code]/   # see 09_03 (M02) + 07_01 (L02)
    │   ├── 07_04_Belief_State_Planning_POMCP [w/Code]/                   # L08
    │   ├── 07_05_Sequence_Models_for_RL_Decision_Transformer_and_GTrXL [w/Code]/
    │   │   ├── Decision_Transformer [w/Code]/                            # L06
    │   │   └── GTrXL [w/Code]/                                           # L07
    │   ├── 07_06_Memory_and_Attention_Architectures/                     # WikiDocs Part U-M
    │   │   ├── Introduction_to_Memory_and_Attention/
    │   │   ├── Taxonomy_for_Memory_in_RNNs/
    │   │   ├── Memory_Augmented_Neural_Networks/
    │   │   ├── Memory_Models_for_Multiple_Processes/
    │   │   ├── Variational_Memory_in_Generative_Models/
    │   │   ├── Optimal_Writing_Memory/
    │   │   └── Neural_Stored_Program_Memory/
    │   └── 07_07_When_to_Use_Memory_Augmented_Agents/
    │
    ├── Chapter_08_Deep_RL_in_Robotics_and_Games/                          # [~110p]
    │   ├── 08_00_Overview/
    │   ├── 08_01_RL_for_Robotics/
    │   │   ├── Manipulation/
    │   │   ├── Navigation/
    │   │   └── Locomotion/                                               # HalfCheetah results from Ch03-04
    │   ├── 08_02_Sim_to_Real_Transfer/
    │   │   ├── Domain_Randomization/
    │   │   └── Transfer_Learning/                                        # see 09_08
    │   ├── 08_03_RL_for_Autonomous_Driving/
    │   ├── 08_04_RL_for_Games/
    │   │   ├── Atari [w/Code]/                                           # Breakout: Rainbow (E14) vs Dreamer V2/V3 (W09, W10)
    │   │   ├── AlphaGo_and_AlphaZero/
    │   │   └── StarCraft/
    │   ├── 08_05_RL_with_Sensors/
    │   │   ├── Vision/
    │   │   ├── LiDAR/
    │   │   └── GPR_Data/
    │   ├── 08_06_Safety_and_Constraints/
    │   └── 08_07_Real_Time_Control [w/Code]/
    │
    ├── Chapter_09_Advanced_and_Distributed_Deep_RL/                       # [~250p]  repos: WG-RL-12 (09_01-09_02), WG-RL-11 (09_03-09_04)
    │   ├── 09_01_Meta_RL [w/Code]/
    │   │   ├── Meta_Gradient_RL [w/Code]/                                # P01
    │   │   ├── RL2_with_PPO [w/Code]/                                    # P02 (FrozenLake random maps)
    │   │   ├── SNAIL [w/Code]/                                           # P03
    │   │   ├── MAML [w/Code]/                                            # P06
    │   │   ├── MAMBA_Model_Based_Meta_RL [w/Code]/                       # P04
    │   │   ├── MACAW_Offline_Meta_RL [w/Code]/                           # P05
    │   │   ├── SPIRAL_Self_Play_on_Zero_Sum_Games [w/Code]/              # P07
    │   │   ├── SiMPL_Skill_Based_Meta_Policy_Learning [w/Code]/          # P08
    │   │   ├── Pearl_Agent_Library/                                      # P09 (library overview, no algorithm code)
    │   │   └── Harlow_Visual_Fixation_Task [w/Code]/                     # P10
    │   ├── 09_02_Hierarchical_RL [w/Code]/
    │   │   ├── Options_and_Hierarchical_Policies [w/Code]/               # H20
    │   │   └── Curriculum_Learning [w/Code]/                             # H19
    │   ├── 09_03_Large_Scale_Distributed_Agents_Ape_X_IMPALA_Seed_RL [w/Code]/
    │   │   ├── GORILA [w/Code]/                                          # M01
    │   │   ├── Ape_X [w/Code]/                                           # M04
    │   │   ├── IMPALA [w/Code]/                                          # M02
    │   │   ├── SEED_RL [w/Code]/                                         # M03
    │   │   ├── QT_Opt [w/Code]/                                          # M06
    │   │   └── Distributed_PPO_DD_PPO_and_Asynchronous_PPO [w/Code]/     # G03, G04, G05
    │   ├── 09_04_Never_Give_Up_and_Agent57_Exploration_at_Scale [w/Code]/   # M07, M09
    │   ├── 09_05_MuZero_and_Planning_Augmented_Agents/                   # see 04_04 (M08)
    │   ├── 09_06_RL_with_LLM/
    │   ├── 09_07_Multimodal_RL/
    │   ├── 09_08_Transfer_Learning_in_RL/                                # WikiDocs Part U-F
    │   │   ├── Survey_of_Transfer_Learning_on_RL/
    │   │   ├── Transfer_Learning_in_Reinforcement_Learning/
    │   │   └── A_Survey_on_RL/
    │   ├── 09_09_Multi_Task_Deep_RL/                                     # WikiDocs Part U-J
    │   ├── 09_10_Challenges_and_Explainable_Deep_RL/                     # WikiDocs Part U-N
    │   │   ├── Challenges_in_Reinforcement_Learning/
    │   │   └── Explainable_Deep_Reinforcement_Learning/
    │   ├── 09_11_Abstractions_of_General_RL/                             # WikiDocs Part U-Q
    │   │   ├── Introduction/
    │   │   ├── General_Reinforcement_Learning/
    │   │   ├── Abstraction_Reinforcement_Learning/
    │   │   ├── Abstraction_Zoo_State_Only_Abstractions/
    │   │   ├── Abstraction_Zoo_State_Action_Abstractions/
    │   │   ├── Abstraction_Zoo_Extreme_State_Abstractions/
    │   │   ├── Convergence_Guarantees_for_TD_Based_Algorithms/
    │   │   ├── Representation_Guarantees_for_Non_MDP_Homomorphisms/
    │   │   ├── Action_Sequentialization/
    │   │   ├── Abstraction_Learning_Methods/
    │   │   └── Value_Uniform_Abstractions_Empirical_Analysis_and_Conclusion/
    │   └── 09_12_Nonparametric_General_RL/                               # WikiDocs Part U-R
    │       ├── Introduction/
    │       ├── Preliminaries/
    │       ├── Learning/
    │       ├── Acting/
    │       ├── Optimality/
    │       ├── Computability/
    │       └── The_Grain_of_Truth_Problem/
    │
    ├── Chapter_10_Engineering_and_Deployment/                             # [~140p]  repo: WG-RL-13
    │   ├── 10_01_Data_Pipeline [w/Code]/
    │   ├── 10_02_Training_Pipeline [w/Code]/
    │   ├── 10_03_A_Shared_Agent_Core_Reusing_Networks_Buffers_and_Loops_Across_Algorithms [w/Code]/
    │   │   # Shared blocks are maintained once and published as one standalone file per (algorithm, environment).
    │   ├── 10_04_Simulation_Environments/
    │   │   ├── Gymnasium_Representative_Environment_Strategy [w/Code]/
    │   │   │   # Reuses the environments fixed in Volume_10, Chapter_08 (08_03).
    │   │   ├── Isaac_Sim/
    │   │   └── Unity_ML/
    │   ├── 10_05_Framework_Strategy_PyTorch_as_Primary_TensorFlow_and_JAX_for_Comparison [w/Code]/
    │   │   # PyTorch: full algorithm coverage (Ch.01-09).
    │   │   # TensorFlow/JAX: side-by-side reimplementation of a small comparison set only
    │   │   # (DQN, PPO, SAC) to teach framework-level tradeoffs, not full redundant coverage.
    │   ├── 10_06_Distributed_RL_Training [w/Code]/
    │   ├── 10_07_Real_Time_Inference [w/Code]/
    │   ├── 10_08_Edge_AI_Deployment/
    │   │   ├── Jetson/
    │   │   └── TensorRT/
    │   └── 10_09_MLOps_for_RL/
    │
    └── Chapter_11_Experiments_and_Benchmarks/                             # [~95p]  repo: WG-RL-13
        ├── 11_01_Benchmarks/
        │   ├── Atari/
        │   ├── MuJoCo/
        │   ├── CARLA/
        │   └── Custom_Environments/
        ├── 11_02_Evaluation_Methods/
        ├── 11_03_Reproducibility [w/Code]/
        ├── 11_04_Hyperparameter_Tuning [w/Code]/
        └── 11_05_Model_Comparison_Across_Algorithms_and_Frameworks [w/Code]/

# Estimated total: ~1,580 pages (11 chapters)
# Models in this volume: 122 -> repositories WG-RL-03 to WG-RL-12 (WG-RL-13 holds the shared core and benchmarks)
