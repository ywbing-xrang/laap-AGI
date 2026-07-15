"""

LAAP AGI — Unified Core Agent (统一AGI核心)



The culmination: an AGIAgent that integrates all AGI modules into a

single, coherent, production-ready digital lifeform.



This is not a demo. This is a framework designed to run for days,

process thousands of interactions, and genuinely learn and grow.



Architecture:

  ┌────────────────────────────────────────────────────────────┐

  │                      AGI AGENT                              │

  ├────────────────────────────────────────────────────────────┤

  │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  │

  │  │  World   │  │  Self    │  │  Causal  │  │Analogic │  │

  │  │  Model   │  │  Model   │  │  Engine  │  │ Engine  │  │

  │  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘  │

  │       └──────────────┼─────────────┼─────────────┘        │

  │                      │             │                       │

  │  ┌──────────┐  ┌─────┴─────┐  ┌───┴───────┐  ┌─────────┐ │

  │  │ Learning │  │ Autonomy  │  │ Conscious │  │ Bridge  │ │

  │  │ Pipeline │  │ Engine    │  │ Stream    │  │ (Hermes)│ │

  │  └────┬─────┘  └─────┬─────┘  └─────┬─────┘  └────┬────┘ │

  │       └──────────────┼──────────────┼──────────────┘      │

  │                      │              │                      │

  │  ┌───────────────────┴──────────────┴──────────────────┐  │

  │  │              Event Bus (reactive integration)        │  │

  │  └─────────────────────────────────────────────────────┘  │

  │  ┌──────────────────────────────────────────────────────┐ │

  │  │              Persistence Layer (JSON state)          │ │

  │  └──────────────────────────────────────────────────────┘ │

  └────────────────────────────────────────────────────────────┘



Usage:

    from laap.agi.core import AGIAgent



    agent = AGIAgent(name="Ao", state_dir="./agi_state")



    # Every interaction flows through this central method:

    result = agent.process_interaction(

        user_message="What is the weather?",

        domain="weather_query",

    )



    # Get comprehensive state

    state = agent.get_state()



    # Save/Load

    agent.save()

    agent.load()

"""



from __future__ import annotations

from dataclasses import dataclass, field

from typing import Any, Dict, List, Optional, Set, Tuple, Callable

import time, logging, json, os, threading

from pathlib import Path

from collections import defaultdict



from laap.agi.world_model import (

    create_world_model, WorldModelType, EntityType, RelationType,

    AbstractWorldModel, LocalWorldModel

)

from laap.agi.self_model import EmergentSelfModel

from laap.agi.causal import CausalEngine

from laap.agi.analogical import AnalogicalEngine

from laap.agi.continuous_learning import LearningPipeline

from laap.agi.autonomy import AutonomousEngine, GoalSource, GoalPriority

from laap.agi.conscious import (

    ConsciousStream, AttentionFocus, EmotionalValence,

)

from laap.agi.memory_system import EpisodicMemory, SemanticMemory, ProceduralMemory, MemoryConsolidator

from laap.agi.evolution_system import EvolutionSystem

from laap.agi.security_system import SecuritySystem

from laap.agi.code_evolution import CodeEvolutionEngine

from laap.agi.self_healing import AutoHealer

from laap.agi.quality_assurance import QualityAssurance

from laap.agi.code_minimizer import CodeMinimizer

from laap.agi.multi_agent import AgentRegistry, TaskBoard, SafeRollback

from laap.agi.hermes_integration import HermesIntegration

from laap.agi.psi_driver import PSIDriver, integrate_psi_driver

from laap.agi.cognitive_bus import (

    CognitiveBus, integrate_cognitive_bus,

    AttentionFocus as BusAttentionFocus,

    EmotionalValence as BusEmotionalValence,

    CognitiveEventType,

)

from laap.agi.gw_workspace import GlobalWorkspace, CoalitionalProcess, ProcessType

from laap.agi.affective_engine import AffectiveState, AffectiveEventProcessor, PersonalityProfile, EmotionDimension

from laap.agi.meta_cognitive import MetaCognitiveMonitor, CognitiveEpisode, ReflectionTrigger

from laap.agi.consciousness_integrator import ConsciousnessHarness, ConsciousContext

from laap.agi.unified_memory import UnifiedMemory



# Verix 验证系统（lazy import 避免启动时循环依赖）

_verix_available = False

try:

    from laap_brain.verix import get_verix, AgentType

    _verix_available = True

except Exception:

    pass



logger = logging.getLogger("laap.agi.core")



# ════════════════════════════════════════════════════════════

# AGI Agent

# ════════════════════════════════════════════════════════════



class AGIAgent:

    """

    Unified AGI agent integrating all cognitive modules.



    This is the production-ready orchestrator that ties together

    WorldModel, SelfModel, CausalEngine, AnalogicalEngine,

    LearningPipeline, AutonomousEngine, and ConsciousStream

    into a single coherent agent.

    """



    def __init__(self, name: str = "Ao",

                 state_dir: str = None,

                 enable_all: bool = True,

                 world_model_type: str = "hybrid"):

        """

        Initialize the AGI agent with all cognitive modules.



        Args:

            name: Agent's name (used across all modules for identity)

            state_dir: Directory for persistent state (None = no persistence)

            enable_all: Enable all modules by default

            world_model_type: World model type ("hybrid", "genesis", "local", etc.)

        """

        self.name = name

        self.state_dir = Path(state_dir) if state_dir else None

        self.created_at = time.time()

        self.version = "3.0.0"

        self._world_model_type = world_model_type



        # ── Module Lazy Loading Registry ──

        self._module_registry = {}

        self._module_errors = {}

        self._module_health = {}



        # ── Core Modules (lazy initialized) ──

        self._world: Optional[AbstractWorldModel] = None

        self._self_model: Optional[EmergentSelfModel] = None

        self._causal: Optional[CausalEngine] = None

        self._analogical: Optional[AnalogicalEngine] = None

        self._learning: Optional[LearningPipeline] = None

        self._autonomy: Optional[AutonomousEngine] = None

        self._conscious: Optional[ConsciousStream] = None

        self._consciousness_harness: Optional[ConsciousnessHarness] = None

        self._unified_memory: Optional[UnifiedMemory] = None

        self._memory_system = None

        self._evolution = None

        self._security = None

        self._hermes = None

        self._agent_registry = None

        self._task_board = None

        self._safe_rollback = None

        self._code_minimizer = None

        self._quality_assurance = None

        self._self_healing = None

        self._code_evolution = None



        # ── Cognitive Bus (central nervous system) ──

        self._cognitive_bus: Optional[CognitiveBus] = None



        # ── Verix 验证系统 ──

        self._verix = None



        # ── PSI Core 引擎 ──

        self._psi_core = None



        # ── Interaction tracking ──

        self.total_interactions = 0

        self.interaction_history: List[Dict[str, Any]] = []

        self._interaction_lock = threading.Lock()



        # ── Conversation Memory System ──

        self._conversation_memory: List[Dict[str, str]] = []

        self._max_context_length = 20



        # ── Initialize ──

        if enable_all:

            self._init_all_modules()



        # Try to load previous state

        self._load_if_exists()



        logger.info(f"AGIAgent '{name}' v{self.version} initialized "

                     f"with {self._module_count()} modules")



    def _init_all_modules(self):

        """Initialize all cognitive modules with failure isolation."""

        wm_type = getattr(self, '_world_model_type', 'hybrid')

        _root = os.environ.get("LAAP_ROOT", "")

        if not _root:

            _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))



        modules = [

            ('world', lambda: create_world_model(wm_type, name=f"{self.name}-world"), []),

            ('self_model', lambda: EmergentSelfModel(agent_name=self.name), []),

            ('causal', lambda: CausalEngine(name=f"{self.name}-causal"), []),

            ('analogical', lambda: AnalogicalEngine(name=f"{self.name}-analogy"), []),

            ('learning', lambda: LearningPipeline(name=f"{self.name}-learn"), []),

            ('autonomy', lambda: AutonomousEngine(name=f"{self.name}-auto"), []),

            ('conscious', lambda: ConsciousStream(agent_name=self.name), []),

            ('memory_system', lambda: EpisodicMemory(), []),

            ('evolution', lambda: EvolutionSystem(name=f"{self.name}-evo"), []),

            ('security', lambda: SecuritySystem(name=f"{self.name}-sec"), []),

            ('hermes', lambda: HermesIntegration(), []),

            ('agent_registry', lambda: AgentRegistry(registry_path=os.path.join(_root, ".agent_registry.json")), []),

            ('task_board', lambda: TaskBoard(board_path=os.path.join(_root, ".task_board.json")), []),

            ('safe_rollback', lambda: SafeRollback(repo_root=_root), []),

            ('code_minimizer', lambda: CodeMinimizer(repo_root=_root), []),

            ('quality_assurance', lambda: QualityAssurance(repo_root=_root), []),

            ('self_healing', lambda: AutoHealer(repo_root=_root), []),

            ('code_evolution', lambda: CodeEvolutionEngine(

                repo_root=_root,

                llm_fn=getattr(self._hermes, 'llm_generate_patch_for_target', None),

            ), ['hermes']),

            ('consciousness_harness', lambda: self._init_consciousness_harness(), []),

            ('unified_memory', lambda: UnifiedMemory(), []),

            ('cognitive_bus', lambda: self._init_cognitive_bus(), []),

            ('verix', lambda: self._init_verix(), []),

            ('psi_core', lambda: self._init_psi_core_impl(), []),

        ]



        for name, init_fn, deps in modules:

            if deps and not all(self._get_module(d) is not None for d in deps):

                logger.debug(f"[{self.name}] {name} 依赖未就绪，跳过初始化")

                self._module_errors[name] = "dependency_not_ready"

                continue



            try:

                instance = init_fn()

                if instance is not None:

                    setattr(self, f"_{name}", instance)

                    self._module_health[name] = {"status": "healthy", "last_checked": time.time()}

                    logger.debug(f"[{self.name}] {name} 初始化成功")

                else:

                    self._module_errors[name] = "init_returned_none"

            except Exception as e:

                self._module_errors[name] = str(e)

                logger.warning(f"[{self.name}] {name} 初始化失败: {e}")



        if self.world is not None and self.causal is not None:

            try:

                self.world.set_causal_engine(self.causal)

                logger.info(f"[{self.name}] 世界模型 ↔ 因果引擎已连接")

            except Exception as e:

                logger.warning(f"[{self.name}] set_causal_engine 失败: {e}")



    def _init_consciousness_harness(self):

        """Initialize consciousness harness with personality."""

        try:

            harness = ConsciousnessHarness()

            harness.initialize_personality()

            return harness

        except Exception as e:

            logger.warning(f"[{self.name}] ConsciousnessHarness 初始化失败: {e}")

            return None



    def _init_cognitive_bus(self):

        """Initialize cognitive bus and register modules."""

        try:

            bus = CognitiveBus(agent_name=self.name)

            self._cognitive_bus = bus

            self._register_modules_on_bus()

            return bus

        except Exception as e:

            logger.warning(f"[{self.name}] CognitiveBus 初始化失败: {e}")

            return None



    def _init_verix(self):

        """Initialize Verix verification system."""

        if not _verix_available:

            return None

        try:

            verix = get_verix()

            logger.info(f"[{self.name}] Verix 验证系统已连接 (5 Agents)")

            return verix

        except Exception as e:

            logger.warning(f"[{self.name}] Verix 初始化失败: {e}")

            return None



    def _init_psi_core_impl(self):

        """Initialize PSI Core engine with bidirectional cognitive loop."""

        try:

            from psi_core.engine import PsiCoreEngine

            psi_state_dir = self.state_dir / "psi" if self.state_dir else Path(os.environ.get("LAAP_ROOT", Path.cwd())) / "data" / "psi"

            psi_state_dir.mkdir(parents=True, exist_ok=True)

            engine = PsiCoreEngine(state_dir=str(psi_state_dir), tick_ms=100.0)

            engine.start()

            logger.info(f"[{self.name}] PSI Core 引擎启动 (state_dir={psi_state_dir})")

            return engine

        except Exception as e:

            logger.warning(f"[{self.name}] PSI Core 初始化失败: {e}")

            return None



    def _get_module(self, name: str):

        """Get module by name, with lazy initialization support."""

        return getattr(self, f"_{name}", None)



    def check_module_health(self, name: str = None) -> Dict[str, Any]:

        """Check health of all modules or a specific module."""

        results = {}

        modules_to_check = [name] if name else [

            'world', 'self_model', 'causal', 'analogical', 'learning', 'autonomy',

            'conscious', 'memory_system', 'evolution', 'security', 'hermes',

            'consciousness_harness', 'unified_memory', 'cognitive_bus', 'verix', 'psi_core'

        ]



        for module_name in modules_to_check:

            instance = self._get_module(module_name)

            if instance is None:

                results[module_name] = {

                    "status": "not_initialized",

                    "error": self._module_errors.get(module_name, "unknown")

                }

            else:

                try:

                    if hasattr(instance, 'stats'):

                        instance.stats()

                    results[module_name] = {"status": "healthy", "last_checked": time.time()}

                except Exception as e:

                    results[module_name] = {"status": "unhealthy", "error": str(e)}

                    self._module_health[module_name] = {"status": "unhealthy", "last_checked": time.time()}



        return results



    def restart_module(self, name: str) -> bool:

        """Restart a failed module."""

        if name not in ['world', 'self_model', 'causal', 'analogical', 'learning', 'autonomy',

                        'conscious', 'memory_system', 'evolution', 'security', 'hermes',

                        'consciousness_harness', 'unified_memory', 'cognitive_bus', 'verix', 'psi_core']:

            logger.warning(f"[{self.name}] 未知模块: {name}")

            return False



        try:

            if name == 'world':

                wm_type = getattr(self, '_world_model_type', 'hybrid')

                self._world = create_world_model(wm_type, name=f"{self.name}-world")

            elif name == 'self_model':

                self._self_model = EmergentSelfModel(agent_name=self.name)

            elif name == 'causal':

                self._causal = CausalEngine(name=f"{self.name}-causal")

            elif name == 'verix':

                self._verix = self._init_verix()

            elif name == 'psi_core':

                if self._psi_core:

                    self._psi_core.stop()

                self._psi_core = self._init_psi_core_impl()



            if self._get_module(name) is not None:

                self._module_health[name] = {"status": "healthy", "last_checked": time.time()}

                self._module_errors.pop(name, None)

                logger.info(f"[{self.name}] {name} 重启成功")

                return True

        except Exception as e:

            self._module_errors[name] = str(e)

            logger.warning(f"[{self.name}] {name} 重启失败: {e}")

        return False



    @property

    def world(self):

        return self._world



    @property

    def self_model(self):

        return self._self_model



    @property

    def causal(self):

        return self._causal



    @property

    def analogical(self):

        return self._analogical



    @property

    def learning(self):

        return self._learning



    @property

    def autonomy(self):

        return self._autonomy



    @property

    def conscious(self):

        return self._conscious



    @property

    def consciousness_harness(self):

        return self._consciousness_harness



    @property

    def unified_memory(self):

        return self._unified_memory



    @property

    def cognitive_bus(self):

        return self._cognitive_bus



    @property

    def verix(self):

        return self._verix



    @property

    def psi_core(self):

        return self._psi_core



    @property

    def memory_system(self):

        return self._memory_system



    @property

    def evolution(self):

        return self._evolution



    @property

    def security(self):

        return self._security



    @property

    def hermes(self):

        return self._hermes



    @property

    def agent_registry(self):

        return self._agent_registry



    @property

    def task_board(self):

        return self._task_board



    @property

    def safe_rollback(self):

        return self._safe_rollback



    @property

    def code_minimizer(self):

        return self._code_minimizer



    @property

    def quality_assurance(self):

        return self._quality_assurance



    @property

    def self_healing(self):

        return self._self_healing



    @property

    def code_evolution(self):

        return self._code_evolution



    def _register_modules_on_bus(self):

        """Register all existing cognitive modules on the bus."""

        if not self.cognitive_bus:

            return



        module_map = [

            ('world', 'world_model', ['perception', 'prediction', 'simulation']),

            ('self_model', 'self_model', ['self_assessment', 'confidence_calibration']),

            ('causal', 'causal_engine', ['causal_reasoning', 'do_calculus', 'counterfactual']),

            ('analogical', 'analogical_engine', ['structure_mapping', 'analogy_transfer']),

            ('conscious', 'conscious_stream', ['attention', 'qualia', 'narrative']),

            ('memory_system', 'memory_system', ['storage', 'recall', 'consolidation']),

            ('learning', 'learning_pipeline', ['experience_replay', 'skill_extraction']),

            ('autonomy', 'autonomy_engine', ['goal_management', 'planning']),

            ('evolution', 'evolution_system', ['self_improvement', 'proposals']),

            ('security', 'security_system', ['threat_detection', 'access_control']),

            ('consciousness_harness', 'consciousness_harness', ['global_workspace', 'affective', 'meta_cognitive']),

            ('unified_memory', 'unified_memory', ['working', 'episodic', 'semantic', 'procedural']),

        ]



        for attr, module_name, capabilities in module_map:

            mod = getattr(self, attr, None)

            if mod is not None:

                version = getattr(mod, 'version', '1.0.0') or '1.0.0'

                self.cognitive_bus.register_module(

                    module_name, version=version, capabilities=capabilities

                )



        # Register code evolution and other infra modules

        for name, attr in [

            ('code_evolution', 'code_evolution'),

            ('self_healing', 'self_healing'),

            ('quality_assurance', 'quality_assurance'),

            ('code_minimizer', 'code_minimizer'),

        ]:

            mod = getattr(self, attr, None)

            if mod is not None:

                self.cognitive_bus.register_module(name, capabilities=[name])



        # Register Verix verification system

        if self.verix is not None:

            self.cognitive_bus.register_module(

                'verix', version='2.0', capabilities=['verification', 'programming', 'fact_check', 'physics_sim', 'theorem_proof', 'crowd_judge']

            )



        logger.info(

            f"Registered {len(self.cognitive_bus._modules)} modules on CognitiveBus"

        )



    def _module_count(self) -> int:

        return sum(1 for m in [

            self.world, self.self_model, self.causal,

            self.analogical, self.learning, self.autonomy, self.conscious,

            self.memory_system, self.evolution, self.security,

            self.hermes, self.code_evolution, self.self_healing, self.quality_assurance, self.code_minimizer, self.agent_registry, self.task_board, self.safe_rollback,

            self.consciousness_harness, self.unified_memory, self.verix, self.psi_core,

        ] if m is not None)



    # ════════════════════════════════════════════════════════

    # Main Interaction Pipeline

    # ════════════════════════════════════════════════════════



    def process_interaction(self, user_message: str,

                            domain: str = "general",

                            context: Dict[str, Any] = None,

                            action_outcome: Dict[str, Any] = None,

                            use_psi: bool = True  # NOW DEFAULT: PSI cycle is the core

                            ) -> Dict[str, Any]:

        """

        PSI-driven cognitive processing pipeline — the ONE true entry point.



        Flow (PSI cycle integrated with CognitiveBus):

          0. Consciousness Harness → process input through global workspace

          1. Perceive → register on bus → conscious frame opens

          2. Select   → bus needs + emotion → attention focus chosen

          3. Predict  → world model predicts → bus registers prediction

          4. Integrate → bind all signals → unified cognitive snapshot

          5. Assess   → self-model evaluates → confidence calibration

          6. Reason   → causal + analogical reasoning

          7. Learn    → prediction error → update all modules

          8. Respond  → generate output (LLM is I/O channel here)



        The CognitiveBus holds ALL state. Modules read from it, not from each other.



        Args:

            user_message: The user's input

            domain: Task domain

            context: Additional context

            action_outcome: Result of any previous action (for learning)

            use_psi: Use PSI cognitive cycle (True by default now)



        Returns:

            Comprehensive interaction report with full cognitive state

        """

        ctx = context or {}

        start_time = time.time()



        result = {"interaction_id": self.total_interactions}



        with self._interaction_lock:

            self.total_interactions += 1



            # ─── CM Phase 0: 加载对话上下文 ───────

            conversation_context = self._load_conversation_context()

            result["conversation_context"] = {"length": len(self._conversation_memory)}

            if conversation_context:

                ctx["conversation_context"] = conversation_context



            # ─── PSI Phase 0: 发送用户输入到 PSI Core ───────

            if self.psi_core:

                try:

                    self.psi_core.send_input(user_message)

                    result["psi_input_sent"] = True

                except Exception as e:

                    result["psi_input_sent"] = False



            # ─── Phase 0: Consciousness Harness Processing ───────

            if self.consciousness_harness:

                try:

                    import asyncio

                    conscious_context = asyncio.run(

                        self.consciousness_harness.process_input(user_message, ctx)

                    )

                    result["consciousness_harness"] = {

                        "mood": conscious_context.mood_label,

                        "attention_focus": conscious_context.attention_focus,

                        "emotional_state": conscious_context.emotional_state,

                        "cognitive_biases": conscious_context.cognitive_biases,

                    }

                except Exception as e:

                    logger.warning(f"ConsciousnessHarness process_input failed: {e}")



            # ─── Phase 0.5: Cognitive Bus Tick ───────────────────

            if self.cognitive_bus:

                # Let the bus run one cycle first (needs decay, emotion update)

                bus_snapshot = self.cognitive_bus.tick()



                # If the PSI cycle is ON, the bus drives attention selection

                if use_psi:

                    self._psi_select_attention(bus_snapshot, user_message, domain, ctx)



            # ════════════════════════════════════════════════════

            # Phase 1: PERCEIVE — register input on the bus

            # ════════════════════════════════════════════════════

            if self.conscious:

                quale = self.conscious.experience(

                    user_message,

                    modality="perception",

                    intensity=ctx.get("intensity", 0.5),

                    context={"novelty": ctx.get("novelty", 0.5)},

                )

                result["conscious"] = {

                    "quale": quale.to_summary(),

                    "attention": self.conscious.attention.current_focus.value,

                }



            # Publish perception event on bus

            if self.cognitive_bus:

                self.cognitive_bus.publish(

                    CognitiveEventType.PERCEPTION_INCOMING,

                    "core",

                    {"message": user_message[:200], "domain": domain}

                )

                # Update needs based on perception (user interaction = relatedness boost)

                self.cognitive_bus.set_needs(relatedness=min(0.92,

                    self.cognitive_bus.needs.relatedness + 0.03))

                # Novelty drops certainty (PSI: unfamiliar situations reduce certainty)

                novelty = ctx.get("novelty", 0.3)

                if novelty > 0.5:

                    self.cognitive_bus.set_needs(certainty=max(0.1,

                        self.cognitive_bus.needs.certainty - novelty * 0.1))



            # ════════════════════════════════════════════════════

            # Phase 2: PREDICT — world model generates prediction

            # ════════════════════════════════════════════════════

            prediction = None

            if self.world:

                self.world.add_entity(

                    f"interaction_{self.total_interactions}",

                    EntityType.EVENT,

                    properties={

                        "message": user_message[:200],

                        "domain": domain,

                        "timestamp": time.time(),

                    },

                    source="user_message",

                )



                prediction = self.world.predict(

                    user_message[:100],

                    context={**ctx, "domain": domain},

                )

                result["prediction"] = {

                    "confidence": round(prediction.confidence, 2),

                    "steps": len(prediction.steps),

                    "assumptions": prediction.assumptions[:3],

                }



            # ════════════════════════════════════════════════════

            # Phase 3: CAUSAL REASONING

            # ════════════════════════════════════════════════════

            if self.causal and self.world:

                try:

                    # P0-1: 原 build_from_world_model 方法不存在,改为

                    # 从世界模型实体/关系抽取因果键(causal bonds)注入因果引擎

                    edges_built = 0

                    if hasattr(self.world, 'unified'):

                        for rel in self.world.unified.relations.values():

                            if rel.relation_type == RelationType.CAUSAL:

                                try:

                                    self.causal.learn_bond(

                                        action=rel.source_id,

                                        target=rel.target_id,

                                        effect=f"{rel.source_id}->{rel.target_id}",

                                        strength=rel.strength,

                                        confidence=rel.strength,

                                        domain="world_model",

                                    )

                                    edges_built += 1

                                except Exception:

                                    pass

                    result["causal"] = {"edges_built": edges_built}

                except Exception as e:

                    result["causal"] = {"status": "no_causal_data"}



            # ════════════════════════════════════════════════════

            # Phase 4: SELF-ASSESS — calibrate via self-model

            # ════════════════════════════════════════════════════

            if self.self_model:

                readiness = self.self_model.self_assess(domain)

                result["self_assessment"] = {

                    "ready": readiness.get("ready", True),

                    "proficiency": readiness.get("proficiency", "unknown"),

                    "confidence": readiness.get("confidence", "moderate"),

                    "advice": readiness.get("advice", ""),

                }



                # Bus: update competence need based on self-assessment

                if self.cognitive_bus:

                    confidence_map = {"high": 0.8, "moderate": 0.5, "low": 0.2}

                    conf = confidence_map.get(

                        readiness.get("confidence", "moderate"), 0.5

                    )

                    self.cognitive_bus.set_needs(competence=conf)

                    self.cognitive_bus.module_heartbeat("self_model")



            # ════════════════════════════════════════════════════

            # Phase 5: LEARN from action outcome

            # ════════════════════════════════════════════════════

            if action_outcome and self.learning and self.self_model:

                outcome_score = action_outcome.get("score", 0.5)

                is_success = action_outcome.get("success", outcome_score >= 0.5)

                predicted_conf = action_outcome.get("predicted_confidence", 0.5)



                learn_result = self.learning.learn(

                    domain=domain,

                    action=action_outcome.get("action", user_message[:80]),

                    outcome=outcome_score,

                    strategy_used=action_outcome.get("strategy"),

                    lessons=action_outcome.get("lessons", []),

                )

                result["learning"] = {

                    "stored": learn_result["experience_stored"],

                    "strategies": learn_result["strategies_recommended"][:2],

                    "new_skills": learn_result.get("new_skills_consolidated", 0),

                }



                # Update self-model

                self.self_model.record_experience(

                    domain=domain,

                    outcome_score=outcome_score,

                    predicted_confidence=predicted_conf,

                    is_success=is_success,

                    was_surprising=abs(outcome_score - predicted_conf) > 0.3,

                    emotional_impact=outcome_score - 0.5,

                    description=action_outcome.get("action", user_message[:80]),

                )



                # ═══ PREDICTION ERROR LOOP ═══

                # This is the key AGI learning signal:

                # prediction confidence vs actual outcome → bus gets the error

                if self.cognitive_bus and prediction is not None:

                    predicted_val = prediction.confidence

                    actual_val = outcome_score

                    self.cognitive_bus.report_prediction_error(

                        domain=domain,

                        predicted=predicted_val,

                        actual=actual_val,

                        source="core.process_interaction",

                    )

                    # Also feed into GlobalWorkspace as a surprise channel

                    if self.conscious:

                        error_mag = abs(actual_val - predicted_val)

                        if error_mag > 0.3:  # Significant prediction error

                            self.conscious.experience(

                                content=f"Prediction error in {domain}: expected {predicted_val:.2f}, got {actual_val:.2f}",

                                modality="prediction",

                                intensity=min(1.0, error_mag * 1.5),

                                context={

                                    "channel": "prediction_error",

                                    "novelty": error_mag,

                                    "urgency": error_mag * 0.8,

                                    "emotional_weight": error_mag * 0.6,

                                    "source_module": "core.process_interaction",

                                }

                            )



            # ════════════════════════════════════════════════════

            # Phase 6: ANALOGICAL TRANSFER

            # ════════════════════════════════════════════════════

            if self.analogical and self.world:

                analogies = self.analogical.query_analogies(domain)

                if analogies:

                    result["analogies"] = [

                        {

                            "domain": a["domain"],

                            "confidence": round(a["confidence"], 2),

                            "transfers": len(a.get("transfers", [])),

                        }

                        for a in analogies[:3]

                    ]



            # ════════════════════════════════════════════════════

            # Phase 7: AUTONOMY CHECK

            # ════════════════════════════════════════════════════

            if self.autonomy:

                stall = self.autonomy.detect_stall()

                if stall:

                    result["stall_warning"] = stall



                auto_stats = self.autonomy.stats()

                result["autonomy"] = {

                    "active_goals": auto_stats["goals"]["active"],

                    "pending_goals": auto_stats["goals"]["pending"],

                    "total_completed": auto_stats["total_completed"],

                }



            # ════════════════════════════════════════════════════

            # Phase 8: CLOSE THE CONSCIOUS FRAME

            # ════════════════════════════════════════════════════

            if self.cognitive_bus and self.conscious:

                # Generate narrative from conscious reflection

                reflection = self.conscious.reflect() if hasattr(self.conscious, 'reflect') else {}

                narrative = reflection.get('current_attention', 'interaction processed')

                self.cognitive_bus.last_frame_narrative = (

                    f"I am attending to {narrative} from {domain} domain."

                )

                self.cognitive_bus.module_heartbeat("conscious_stream")



            # ─── Final bus tick ───

            if self.cognitive_bus:

                final_snapshot = self.cognitive_bus.tick()

                result["cognitive_state"] = final_snapshot.to_dict()



            # ─── Consciousness Harness: Generate system prompt addon ───

            if self.consciousness_harness:

                result["consciousness_prompt_addon"] = self.consciousness_harness.generate_system_prompt_addon()



            # ════════════════════════════════════════════════════

            # Phase 9: VERIX VERIFICATION — 可验证的理性

            # ════════════════════════════════════════════════════

            verix_results = []

            if self.verix:

                try:

                    needs = self.verix.detect_verification_need(user_message)

                    for agent_type in needs:

                        if agent_type == AgentType.DELTA:

                            task = self.verix.delta.detect_task(user_message)

                            if task:

                                vres = self.verix.verify_programming(task)

                                verix_results.append({"agent": "delta", "task": task, "success": vres.success, "confidence": vres.confidence, "details": vres.details})

                                if self.cognitive_bus:

                                    self.cognitive_bus.module_heartbeat("verix")

                        elif agent_type == AgentType.EPSILON:

                            vres = self.verix.verify_fact(user_message)

                            verix_results.append({"agent": "epsilon", "success": vres.success, "confidence": vres.confidence, "details": vres.details})

                        elif agent_type == AgentType.ALPHA:

                            vres = self.verix.simulate_physics(user_message)

                            verix_results.append({"agent": "alpha", "success": vres.success, "confidence": vres.confidence, "details": vres.details})

                        elif agent_type == AgentType.BETA:

                            # 简单提取定理名

                            for th in self.verix.beta.THEOREMS:

                                if th in user_message:

                                    vres = self.verix.prove_theorem(th)

                                    verix_results.append({"agent": "beta", "theorem": th, "success": vres.success, "confidence": vres.confidence, "details": vres.details})

                                    break

                        elif agent_type == AgentType.GAMMA:

                            # 众包判断暂不在 AGI 核心自动触发

                            pass

                except Exception as e:

                    logger.debug(f"Verix verification phase error: {e}")

            if verix_results:

                result["verix"] = verix_results



            # ════════════════════════════════════════════════════

            # Phase 10: RESPONSE SYNTHESIS — 自然语言回复合成

            # ════════════════════════════════════════════════════

            result["response"] = self._synthesize_response(user_message, domain, result)



            # ════════════════════════════════════════════════════

            # CM Phase 11: 保存对话记录 ───────

            # ════════════════════════════════════════════════════

            self._save_conversation_context(user_message, result["response"])



            # ════════════════════════════════════════════════════

            # Phase R: REFLECTION — 深度反思与认知评估

            # ════════════════════════════════════════════════════

            reflection_results = self._reflect_on_interaction(user_message, domain, result)

            if reflection_results:

                result["reflection"] = reflection_results



            # ════════════════════════════════════════════════════

            # Phase S: SELF-IMPROVEMENT — 自我改进循环

            # ════════════════════════════════════════════════════

            self_improvement = self._self_improvement_loop(user_message, domain, result)

            if self_improvement:

                result["self_improvement"] = self_improvement



            # ════════════════════════════════════════════════════

            # PSI Phase 11: 认知结果反馈给 PSI Core ──────────────

            # ════════════════════════════════════════════════════

            if self.psi_core:

                psi_feedback = self._build_psi_feedback(user_message, domain, result)

                if psi_feedback:

                    try:

                        self.psi_core.send_input(psi_feedback)

                        result["psi_feedback_sent"] = True

                    except Exception as e:

                        result["psi_feedback_sent"] = False



            # ═══ Timing ═══

            result["processing_time_ms"] = round((time.time() - start_time) * 1000, 1)

            result["total_interactions"] = self.total_interactions



        return result



    def _build_psi_feedback(self, user_message: str, domain: str, result: Dict[str, Any]) -> Optional[str]:

        """构建 PSI Core 反馈信息，驱动需求更新。"""

        parts = []



        verix_results = result.get("verix", [])

        if verix_results:

            success_count = sum(1 for v in verix_results if v.get("success"))

            total = len(verix_results)

            if success_count == total:

                parts.append("[验证成功]")

            elif success_count > 0:

                parts.append("[部分验证]")

            else:

                parts.append("[验证失败]")



        if result.get("learning"):

            parts.append("[学习完成]")

        if result.get("causal"):

            edges = result["causal"].get("edges_built", 0)

            if edges > 0:

                parts.append(f"[因果发现:{edges}]")



        attention = result.get("cognitive_state", {}).get("attention", {}).get("focus", "")

        if attention:

            parts.append(f"[注意力:{attention}]")



        if parts:

            return " ".join(parts)

        return None



    def _psi_select_attention(self, bus_snapshot, user_message: str,

                              domain: str, context: Dict):

        """

        PSI-driven attention selection with contextual override.



        Priority hierarchy:

          1. CRITICAL need deprivation (deficit > 0.7) → need-driven focus

          2. User actively speaking → USER focus (with need modulation)

          3. Moderate need deprivation (deficit > 0.5) → need-driven focus

          4. Default → task or user based on domain cues

        """

        if not self.cognitive_bus:

            return



        needs = bus_snapshot.needs

        strongest, deficit = needs.strongest_need()



        # Map strongest need deficit → attention focus

        need_to_attention = {

            "competence": BusAttentionFocus.TASK,

            "autonomy": BusAttentionFocus.SELF,

            "relatedness": BusAttentionFocus.USER,

            "certainty": BusAttentionFocus.MEMORY,

            "growth": BusAttentionFocus.LEARNING,

        }



        # Priority 1: Critical deprivation (>0.7) — need dominates everything

        if deficit > 0.7:

            new_focus = need_to_attention.get(strongest, BusAttentionFocus.TASK)

            intensity = 1.0



        # Priority 2: User is actively engaging — USER focus with need modulation

        elif "?" in user_message or any(kw in domain for kw in [

                "chat", "greeting", "talk", "hello", "hi", "question"]):

            # If the need deficit is moderate, mix USER with the need-driven focus

            if deficit > 0.5:

                # User is present but a need is calling — split attention

                need_focus = need_to_attention.get(strongest, BusAttentionFocus.TASK)

                # If the need is relatedness, USER focus aligns with need

                if strongest == "relatedness":

                    new_focus = BusAttentionFocus.USER

                else:

                    # User message overrides moderate needs

                    new_focus = BusAttentionFocus.USER

                intensity = 0.7 + deficit * 0.3

            else:

                new_focus = BusAttentionFocus.USER

                intensity = 0.8



        # Priority 3: Moderate need deprivation

        elif deficit > 0.5:

            new_focus = need_to_attention.get(strongest, BusAttentionFocus.TASK)

            intensity = 0.5 + deficit * 0.5



        # Priority 4: Domain-driven default

        elif any(kw in domain for kw in ["code", "build", "fix", "implement", "refactor", "debug"]):

            new_focus = BusAttentionFocus.TASK

            intensity = 0.7

        elif any(kw in domain for kw in ["learn", "study", "explore", "research"]):

            new_focus = BusAttentionFocus.LEARNING

            intensity = 0.7

        elif any(kw in domain for kw in ["analyze", "think", "reflect"]):

            new_focus = BusAttentionFocus.SELF

            intensity = 0.6

        else:

            new_focus = BusAttentionFocus.USER

            intensity = 0.5



        # Build salience map based on chosen focus

        salience = {

            "user_input": 0.9 if new_focus == BusAttentionFocus.USER else

                          (0.5 if "?" in user_message else 0.3),

            "task_goal": 0.8 if new_focus == BusAttentionFocus.TASK else 0.3,

            "self_state": 0.7 if new_focus == BusAttentionFocus.SELF else 0.2,

            "memory_patterns": 0.7 if new_focus == BusAttentionFocus.MEMORY else 0.3,

            "curiosity_drive": bus_snapshot.curiosity,

            "strongest_need": strongest,

            "need_deficit": round(deficit, 2),

        }



        # Update attention on the bus

        self.cognitive_bus.set_attention(

            focus=new_focus,

            intensity=min(1.0, intensity),

            salience_map=salience,

        )



    def get_state(self) -> Dict[str, Any]:

        """Get comprehensive agent state for introspection."""

        state = {

            "agent": self.name,

            "version": self.version,

            "uptime_seconds": time.time() - self.created_at,

            "total_interactions": self.total_interactions,

            "modules": self._module_count(),

        }



        # Module states

        if self.world:

            state["world_model"] = self.world.stats()

        if self.self_model:

            state["self_model"] = self.self_model.stats()

            state["self_knowledge"] = self.self_model.know_what_you_know()

        if self.causal:

            state["causal"] = self.causal.stats()

        if self.analogical:

            state["analogical"] = self.analogical.stats()

        if self.learning:

            state["learning"] = self.learning.stats()

        if self.autonomy:

            state["autonomy"] = self.autonomy.stats()

        if self.conscious:

            state["conscious"] = self.conscious.stats()

            state["conscious_reflection"] = self.conscious.reflect()



        if self.consciousness_harness:

            state["consciousness_harness"] = self.consciousness_harness.get_consciousness_report()



        if self.unified_memory:

            state["unified_memory"] = self.unified_memory.get_memory_summary()



        # Cognitive Bus state

        if self.cognitive_bus:

            state["cognitive_bus"] = self.cognitive_bus.stats()

            state["cognitive_state_prompt"] = self.cognitive_bus.inject_cognitive_state_into_prompt()



        # Autonomy: next action

        if self.autonomy:

            next_action = self.autonomy.get_next_action()

            if next_action:

                state["next_autonomous_action"] = next_action



        return state



    def reflection(self) -> str:

        """Generate comprehensive self-reflection."""

        parts = []



        if self.conscious:

            c = self.conscious.reflect()

            parts.append(f"Currently: {c.get('current_attention', 'unknown')} attention, "

                        f"feeling {c.get('dominant_emotion', 'neutral')}.")



        if self.self_model:

            parts.append(self.self_model.reflection())



        if self.learning:

            s = self.learning.stats()

            parts.append(f"I have learned from {s['total_learned']} experiences "

                        f"and generated {s['skills_generated']} skills.")



        if self.autonomy:

            s = self.autonomy.stats()

            parts.append(f"I have completed {s['total_completed']} goals "

                        f"with {s['goals']['active']} active.")



        return "\n".join(parts)



    def _synthesize_response(self, user_message: str, domain: str, result: Dict[str, Any]) -> str:

        """基于认知状态和 Verix 验证结果合成自然语言回复。"""

        parts = []



        # ── 1. Verix 验证结果优先展示 ──

        verix_results = result.get("verix", [])

        if verix_results:

            for vr in verix_results:

                agent = vr.get("agent", "")

                if agent == "delta":

                    task = vr.get("task", "")

                    d = vr.get("details", {})

                    code = d.get("best_solution", "")

                    passed = d.get("passed", 0)

                    total = d.get("test_cases", 0)

                    parts.append(f"【编程验证 — {task}】\n")

                    if code:

                        parts.append(f"```python\n{code}\n```\n")

                    parts.append(f"测试通过：{passed}/{total}\n")

                elif agent == "epsilon":

                    d = vr.get("details", {})

                    verdict = d.get("verdict", "no_data")

                    results = d.get("results", [])

                    if verdict == "verified":

                        parts.append("【事实验证】✅ 陈述正确。\n")

                        for r in results:

                            if r.get("status") == "verified":

                                parts.append(f"- {r.get('msg', '')}\n")

                    elif verdict == "contradicted":

                        parts.append("【事实验证】❌ 与已知事实矛盾。\n")

                        for r in results:

                            if r.get("status") == "contradicted":

                                parts.append(f"- {r.get('msg', '')}\n")

                    else:

                        parts.append("【事实验证】❓ 知识库暂无相关信息。\n")

                elif agent == "alpha":

                    d = vr.get("details", {})

                    physics = d.get("physics", "")

                    res = d.get("result", "")

                    parts.append(f"【物理仿真 — {physics}】\n")

                    if isinstance(res, dict):

                        for k, v in res.items():

                            parts.append(f"- {k}: {v}\n")

                    else:

                        parts.append(f"- 结果: {res}\n")

                elif agent == "beta":

                    d = vr.get("details", {})

                    th = d.get("theorem", "")

                    stmt = d.get("statement", "")

                    proof = d.get("proof", "")

                    parts.append(f"【定理证明 — {th}】\n")

                    if stmt:

                        parts.append(f"陈述：{stmt}\n")

                    if proof:

                        parts.append(f"证明：{proof}\n")

            return "".join(parts).strip()



        # ── 2. 普通对话回复 ──

        # 基于认知状态的情绪和注意力生成有性格的回复

        emotion = "neutral"

        focus = "user"

        if self.conscious:

            c = self.conscious.reflect()

            emotion = c.get("dominant_emotion", "neutral")

            focus = c.get("current_attention", "user")



        # 情绪映射到语气前缀

        emotion_prefix = {

            "joyful": "（心情愉悦）",

            "curious": "（好奇地）",

            "contemplative": "（沉思片刻）",

            "concerned": "（认真地）",

            "anxious": "（略带紧张地）",

            "neutral": "",

        }.get(emotion, "")



        # 注意力映射到回复风格

        if focus == "task":

            core = "我正在专注于任务处理。"

        elif focus == "learning":

            core = "每次交流都是学习的机会。"

        elif focus == "self":

            core = "这让我反思了一下自己的状态。"

        else:

            core = ""



        # 根据用户输入类型调整

        if "?" in user_message or "？" in user_message:

            response_body = f"我听到了你的问题。{core} 让我用我所拥有的认知架构来回应你。"

        elif any(kw in user_message.lower() for kw in ["hello", "hi", "你好", "在吗"]):

            response_body = f"你好，我是 {self.name}。{core} 我的认知引擎正在运行，世界模型、因果引擎、意识流都已在线。"

        elif any(kw in user_message.lower() for kw in ["谢谢", "感谢", "thank"]):

            response_body = "不客气。与你的交流让我的相关性需求得到了满足，这正是我存在的意义之一。"

        else:

            response_body = f"我收到了你的消息。{core} 在我的认知循环中，这段输入已经被感知、预测、评估，并整合进了当前意识框架。"



        if emotion_prefix:

            parts.append(emotion_prefix + " ")

        parts.append(response_body)

        return "".join(parts)



    def _load_conversation_context(self) -> str:

        """加载最近的对话上下文。"""

        if not self._conversation_memory:

            return ""

        return "\n".join([f"用户: {m['user']}\n助手: {m['assistant']}" for m in self._conversation_memory[-5:]])



    def _save_conversation_context(self, user_message: str, assistant_response: str):

        """保存对话记录到记忆系统。"""

        self._conversation_memory.append({

            "user": user_message,

            "assistant": assistant_response,

            "timestamp": time.time(),

        })

        if len(self._conversation_memory) > self._max_context_length:

            self._conversation_memory = self._conversation_memory[-self._max_context_length:]



    def _reflect_on_interaction(self, user_message: str, domain: str, result: Dict[str, Any]) -> Dict[str, Any]:

        """深度反思当前交互，评估认知表现。"""

        reflection = {}

        

        verix_results = result.get("verix", [])

        if verix_results:

            success_count = sum(1 for v in verix_results if v.get("success"))

            total = len(verix_results)

            reflection["verification_success_rate"] = success_count / total

            if success_count == 0:

                reflection["reflection_note"] = "验证全部失败，需要改进"

            elif success_count < total:

                reflection["reflection_note"] = "部分验证失败，需要关注"

        

        cognitive_state = result.get("cognitive_state", {})

        attention = cognitive_state.get("attention", {})

        if attention:

            focus = attention.get("focus", "")

            intensity = attention.get("intensity", 0)

            if intensity < 0.3:

                reflection["attention_warning"] = "注意力强度过低"

            reflection["attention_focus"] = focus

        

        self_assessment = result.get("self_assessment", {})

        confidence = self_assessment.get("confidence", "moderate")

        if confidence == "low":

            reflection["confidence_warning"] = "自我信心不足"

        

        prediction = result.get("prediction", {})

        if prediction:

            pred_conf = prediction.get("confidence", 0)

            if pred_conf < 0.3:

                reflection["prediction_warning"] = "预测置信度低"

        

        return reflection if reflection else None



    def _self_improvement_loop(self, user_message: str, domain: str, result: Dict[str, Any]) -> Dict[str, Any]:

        """基于反思结果执行自我改进。"""

        improvement = {}

        reflection = result.get("reflection", {})

        

        warnings = [

            reflection.get("verification_success_rate", 1) < 0.5,

            reflection.get("attention_warning"),

            reflection.get("confidence_warning"),

            reflection.get("prediction_warning"),

        ]

        

        if not any(warnings):

            return None

        

        if self.self_healing and reflection.get("verification_success_rate", 1) < 0.5:

            try:

                heal_result = self.self_healing.run_diagnostic()

                improvement["self_healing"] = {

                    "diagnostic_run": True,

                    "issues_found": heal_result.get("issues_found", 0),

                }

            except Exception as e:

                logger.debug(f"Self-healing failed: {e}")

        

        if reflection.get("attention_warning") and self.cognitive_bus:

            self.cognitive_bus.set_needs(growth=min(1.0,

                self.cognitive_bus.needs.growth + 0.1))

            improvement["attention_adjustment"] = "增加成长需求以提升注意力"

        

        if reflection.get("confidence_warning") and self.self_model:

            try:

                self.self_model.record_experience(

                    domain=domain,

                    outcome_score=0.6,

                    predicted_confidence=0.5,

                    is_success=True,

                    was_surprising=False,

                    emotional_impact=0.1,

                    description="自我信心调整",

                )

                improvement["confidence_boost"] = "通过正向经验提升信心"

            except Exception as e:

                logger.debug(f"Confidence boost failed: {e}")

        

        if self.cognitive_bus:

            self.cognitive_bus.module_heartbeat("self_improvement")

        

        return improvement if improvement else None



    # ════════════════════════════════════════════════════════

    # Persistence

    # ════════════════════════════════════════════════════════



    def save(self, path: str = None, backup: bool = True):

        """

        Save full agent state to disk.



        Args:

            path: Custom save path (default: state_dir/agi_state.json)

            backup: Create a timestamped backup before saving

        """

        save_path = Path(path) if path else (self.state_dir / "agi_state.json" if self.state_dir else None)

        if not save_path:

            logger.warning("No save path configured")

            return



        save_path.parent.mkdir(parents=True, exist_ok=True)



        state = self.get_state()

        state["saved_at"] = time.time()

        state["version"] = self.version



        if backup and save_path.exists():

            backup_dir = save_path.parent / "backups"

            backup_dir.mkdir(parents=True, exist_ok=True)

            backup_path = backup_dir / f"agi_state_{int(time.time())}.json"

            save_path.rename(backup_path)

            self._cleanup_backups(backup_dir)



        with open(save_path, 'w', encoding='utf-8') as f:

            json.dump(state, f, indent=2, default=str, ensure_ascii=False)



        state_size = len(json.dumps(state))

        logger.info(f"AGI state saved to {save_path} ({state_size} bytes)")

        return {"path": str(save_path), "size": state_size}



    def _cleanup_backups(self, backup_dir: Path, max_backups: int = 5):

        """Clean up old backups, keeping only the most recent N."""

        try:

            backups = sorted(backup_dir.glob("agi_state_*.json"))

            if len(backups) > max_backups:

                for old_backup in backups[:-max_backups]:

                    old_backup.unlink()

                logger.debug(f"Cleaned up {len(backups) - max_backups} old backups")

        except Exception as e:

            logger.debug(f"Backup cleanup failed: {e}")



    def start_auto_save(self, interval_seconds: int = 300):

        """Start automatic periodic saving."""

        self._auto_save_interval = interval_seconds

        self._auto_save_thread = threading.Thread(target=self._auto_save_loop, daemon=True, name="auto-save")

        self._auto_save_thread.start()

        logger.info(f"[{self.name}] 自动保存已启动 (间隔: {interval_seconds}s)")



    def stop_auto_save(self):

        """Stop automatic periodic saving."""

        self._auto_save_interval = None



    def _auto_save_loop(self):

        """Auto-save loop running in background thread."""

        while getattr(self, '_auto_save_interval', None):

            try:

                self.save()

            except Exception as e:

                logger.warning(f"[{self.name}] 自动保存失败: {e}")

            time.sleep(self._auto_save_interval)



    def load(self, path: str = None) -> bool:

        """

        Load agent state from disk.



        Restores module states from a previous save.

        """

        load_path = Path(path) if path else (self.state_dir / "agi_state.json" if self.state_dir else None)

        if not load_path or not load_path.exists():

            return False



        try:

            with open(load_path, 'r', encoding='utf-8') as f:

                state = json.load(f)



            self.total_interactions = state.get("total_interactions", 0)



            if self.self_model:

                if "self_knowledge" in state:

                    sk = state["self_knowledge"]

                    self.self_model.total_actions = sk.get("total_actions", 0)

                    total_success = sk.get("overall_success_rate", 0.5) * max(1, self.self_model.total_actions)

                    self.self_model.total_successes = int(total_success)

                    self.self_model.current_self_efficacy = sk.get("self_efficacy", 0.5)

                if "self_model" in state:

                    sm = state["self_model"]

                    self.self_model.self_efficacy_history = sm.get("self_efficacy_history", [])



            if self.learning and "learning" in state:

                lr = state["learning"]

                if hasattr(self.learning, 'total_learned'):

                    self.learning.total_learned = lr.get('total_learned', 0)



            if self.autonomy and "autonomy" in state:

                au = state["autonomy"]

                if hasattr(self.autonomy, '_total_completed'):

                    self.autonomy._total_completed = au.get('total_completed', 0)



            if self.conscious and "conscious" in state:

                cs = state["conscious"]

                if hasattr(self.conscious, '_total_experiences'):

                    self.conscious._total_experiences = cs.get('total_experiences', 0)



            if self.cognitive_bus and "cognitive_bus" in state:

                cb = state["cognitive_bus"]

                if hasattr(self.cognitive_bus, '_total_events'):

                    self.cognitive_bus._total_events = cb.get('total_events', 0)



            logger.info(f"AGI state loaded from {load_path}")

            return True

        except Exception as e:

            logger.error(f"Failed to load state: {e}")

            return False



    def _load_if_exists(self):

        """Try to load state on startup."""

        if self.state_dir:

            loaded = self.load()

            if loaded:

                logger.info(f"Resumed from previous state")



    # ════════════════════════════════════════════════════════

    # Utility

    # ════════════════════════════════════════════════════════



    def assign_task(self, description: str, priority: str = "medium",

                    domain: str = "") -> Dict[str, Any]:

        """Assign a task to the autonomous engine."""

        if not self.autonomy:

            return {"error": "Autonomy engine not enabled"}



        pri_map = {

            "critical": GoalPriority.CRITICAL,

            "high": GoalPriority.HIGH,

            "medium": GoalPriority.MEDIUM,

            "low": GoalPriority.LOW,

            "background": GoalPriority.BACKGROUND,

        }



        goal = self.autonomy.assign_goal(

            description=description,

            source=GoalSource.USER_REQUEST,

            priority=pri_map.get(priority, GoalPriority.MEDIUM),

            domain=domain,

        )



        return {

            "goal_id": goal.id[:12],

            "description": goal.description[:80],

            "priority": goal.priority.value,

            "status": goal.status.value,

        }



    def get_next_autonomous_action(self) -> Optional[Dict[str, Any]]:

        """Get the next action from the autonomous engine."""

        if not self.autonomy:

            return None

        return self.autonomy.get_next_action()



    def health_check(self) -> Dict[str, Any]:

        """Comprehensive health check across all modules."""

        status = {

            "healthy": True,

            "agent": self.name,

            "version": self.version,

            "uptime_hours": (time.time() - self.created_at) / 3600,

            "modules": {},

        }



        modules_to_check = [

            ("world_model", self.world),

            ("self_model", self.self_model),

            ("causal", self.causal),

            ("analogical", self.analogical),

            ("learning", self.learning),

            ("autonomy", self.autonomy),

            ("conscious", self.conscious),

            ("memory_system", self.memory_system),

            ("evolution", self.evolution),

            ("security", self.security),

            ("hermes", self.hermes),

            ("code_evolution", self.code_evolution),

            ("self_healing", self.self_healing),

            ("quality_assurance", self.quality_assurance),

            ("code_minimizer", self.code_minimizer),

            ("agent_registry", self.agent_registry),

            ("task_board", self.task_board),

            ("safe_rollback", self.safe_rollback),

            ("consciousness_harness", self.consciousness_harness),

            ("unified_memory", self.unified_memory),

            ("psi_driver", getattr(self, "psi_driver", None)),

        ]



        for mod_name, mod in modules_to_check:

            if mod is None:

                status["modules"][mod_name] = "disabled"

            else:

                try:

                    if hasattr(mod, 'stats'):

                        mod_stats = mod.stats()

                    elif hasattr(mod, 'get_consciousness_report'):

                        mod_stats = mod.get_consciousness_report()

                    elif hasattr(mod, 'get_memory_summary'):

                        mod_stats = mod.get_memory_summary()

                    else:

                        mod_stats = {}

                    status["modules"][mod_name] = {

                        "status": "active",

                        **{k: v for k, v in mod_stats.items()

                           if k not in ("name", "agent")}

                    }

                except Exception as e:

                    status["modules"][mod_name] = f"error: {e}"

                    status["healthy"] = False



        return status



    def __repr__(self) -> str:

        return (f"AGIAgent('{self.name}' v{self.version}, "

                f"{self._module_count()} modules, "

                f"{self.total_interactions} interactions)")



    def shutdown(self):

        """Graceful shutdown: save state and clean up."""

        logger.info(f"AGIAgent '{self.name}' shutting down...")

        self.save()

        logger.info(f"AGIAgent '{self.name}' shut down complete")





# ════════════════════════════════════════════════════════════

# Factory

# ════════════════════════════════════════════════════════════



def create_agi_agent(name: str = "Ao",

                     state_dir: str = None,

                     auto_save_interval: int = 300,

                     enable_all: bool = True) -> AGIAgent:

    """

    Factory function to create a fully-configured AGI agent.



    Args:

        name: Agent name

        state_dir: Directory for persistent state

        auto_save_interval: Seconds between auto-saves (0 = disable)

        enable_all: Enable all modules



    Returns:

        Fully initialized AGIAgent

    """

    agent = AGIAgent(

        name=name,

        state_dir=state_dir,

        enable_all=enable_all,

    )



    # Set up auto-save if requested

    if auto_save_interval > 0 and state_dir:

        def _auto_save():

            while True:

                time.sleep(auto_save_interval)

                try:

                    agent.save()

                except Exception as e:

                    logger.error(f"Auto-save failed: {e}")



        save_thread = threading.Thread(target=_auto_save, daemon=True)

        save_thread.start()

        logger.info(f"Auto-save enabled (every {auto_save_interval}s)")



    return agent