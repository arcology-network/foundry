//! Arcology: Ethereum's EVM plus Arcology's concurrency hooks.

use alloy_evm::{
    Database, EthEvm, EthEvmFactory, Evm, EvmEnv, EvmFactory, eth::EthEvmContext,
    precompiles::PrecompilesMap,
};
use alloy_network::Ethereum;
use alloy_primitives::{Address, TxKind, keccak256};
use foundry_fork_db::DatabaseError;
use revm::{
    context::{
        BlockEnv, ContextTr, Evm as RevmEvm, Journal, LocalContextTr, Transaction, TxEnv,
        result::{EVMError, HaltReason, ResultAndState},
    },
    database_interface::DBErrorMarker,
    handler::{
        EthFrame, EvmTr, FrameResult, Handler, MainnetHandler, PrecompileProvider,
        instructions::EthInstructions,
    },
    inspector::{Inspector, InspectorHandler, NoOpInspector},
    interpreter::{
        CallInputs, FrameInput, GasTracker, InterpreterResult, SharedMemory,
        interpreter::EthInterpreter, interpreter_action::FrameInit,
    },
    primitives::{AddressSet, hardfork::SpecId},
};
use rust_common_lib::execution::{
    self, ApiAddress, ArcologyPrecompiles, CallRouter, I256Handler, RuntimeHandler, SetHandler,
    U256Handler, Uuids,
};
use std::sync::{Arc, LazyLock};

use crate::{
    FoundryContextExt, FoundryInspectorExt,
    backend::{DatabaseExt, JournaledState},
    evm::{FoundryEvmFactory, FoundryEvmNetwork, NestedEvm, NestedEvmFor},
};

/// Ethereum with Arcology's concurrency hooks.
#[derive(Clone, Copy, Debug, Default)]
pub struct ArcologyEvmNetwork;
impl FoundryEvmNetwork for ArcologyEvmNetwork {
    type Network = Ethereum;
    type EvmFactory = ArcologyEvmFactory;
}

/// Forge's Arcology EVM context.
type Context<'db> = EthEvmContext<&'db mut dyn DatabaseExt<ArcologyEvmFactory>>;

type ArcologyEvmHandler<'db, I> =
    MainnetHandler<ArcologyRevmEvm<'db, I>, EVMError<DatabaseError>, EthFrame>;

pub type ArcologyRevmEvm<'db, I> =
    RevmEvm<Context<'db>, I, EthInstructions<EthInterpreter, Context<'db>>, Precompiles, EthFrame>;

/// The engine's EVM factory with the Set, U256, I256 and Runtime hooks: its router goes into every
/// Forge EVM, and its EVMs run the Multiprocessor jobs.
static FACTORY: LazyLock<execution::ArcologyEvmFactory> = LazyLock::new(|| {
    let mut router = CallRouter::new();
    router.register(ApiAddress::Set.address(), SetHandler).unwrap();
    router.register(ApiAddress::U256.address(), U256Handler).unwrap();
    router.register(ApiAddress::I256.address(), I256Handler).unwrap();
    router.register(ApiAddress::Runtime.address(), RuntimeHandler).unwrap();
    execution::ArcologyEvmFactory::try_new(router)
        .expect("an Arcology hook address is an OP precompile")
});

/// Threads running the Multiprocessor jobs of every Forge EVM.
static POOL: LazyLock<Arc<rayon::ThreadPool>> = LazyLock::new(|| {
    Arc::new(rayon::ThreadPoolBuilder::new().build().expect("failed to build the job threads"))
});

/// Builds Ethereum's EVMs: Forge's own EVMs get Arcology's hooks.
#[derive(Clone, Copy, Debug, Default)]
pub struct ArcologyEvmFactory;

/// Ethereum's EVMs, for the paths outside Forge's own EVMs, such as replaying fork transactions.
impl EvmFactory for ArcologyEvmFactory {
    type Evm<DB: Database, I: Inspector<EthEvmContext<DB>>> = EthEvm<DB, I, PrecompilesMap>;
    type Context<DB: Database> = EthEvmContext<DB>;
    type Tx = TxEnv;
    type Error<DBError: DBErrorMarker> = EVMError<DBError>;
    type HaltReason = HaltReason;
    type Spec = SpecId;
    type BlockEnv = BlockEnv;
    type Precompiles = PrecompilesMap;

    /// Builds Ethereum's EVM.
    fn create_evm<DB: Database>(&self, db: DB, input: EvmEnv) -> Self::Evm<DB, NoOpInspector> {
        EthEvmFactory::default().create_evm(db, input)
    }

    /// Builds Ethereum's EVM with an inspector.
    fn create_evm_with_inspector<DB: Database, I: Inspector<Self::Context<DB>>>(
        &self,
        db: DB,
        input: EvmEnv,
        inspector: I,
    ) -> Self::Evm<DB, I> {
        EthEvmFactory::default().create_evm_with_inspector(db, input, inspector)
    }
}

/// Forge's EVMs: Ethereum's, as stock Forge builds them, with Arcology's hooks beside the
/// precompiles.
impl FoundryEvmFactory for ArcologyEvmFactory {
    type Chain = ();
    type FoundryContext<'db> = Context<'db>;

    type FoundryEvm<'db, I: FoundryInspectorExt<Self::FoundryContext<'db>>> =
        EthEvm<&'db mut dyn DatabaseExt<Self>, I, Precompiles>;

    /// Builds Ethereum's EVM.
    fn create_evm_with_context<DB: Database>(
        &self,
        db: DB,
        evm_env: EvmEnv,
        _chain_context: Self::Chain,
    ) -> Self::Evm<DB, NoOpInspector> {
        self.create_evm(db, evm_env)
    }

    /// Builds stock Forge's Ethereum EVM, then wraps its precompiles with Arcology's hooks.
    fn create_foundry_evm_with_inspector<'db, I: FoundryInspectorExt<Self::FoundryContext<'db>>>(
        &self,
        db: &'db mut dyn DatabaseExt<Self>,
        evm_env: EvmEnv,
        _chain_context: Self::Chain,
        inspector: I,
    ) -> Self::FoundryEvm<'db, I> {
        let chain_id = evm_env.cfg_env.chain_id;
        let timestamp = evm_env.block_env.timestamp.saturating_to();
        let mut eth_evm = self.create_evm_with_inspector(db, evm_env, inspector);
        eth_evm.cfg.tx_chain_id_check = true;
        let networks = eth_evm.inspector().get_networks();
        networks.inject_precompiles(eth_evm.precompiles_mut());
        networks.inject_chain_precompiles(eth_evm.precompiles_mut(), chain_id, timestamp);
        let RevmEvm { ctx, inspector, instruction, precompiles, frame_stack } =
            eth_evm.into_inner();
        let precompiles = Precompiles::new(precompiles);
        EthEvm::new(RevmEvm { ctx, inspector, instruction, precompiles, frame_stack }, true)
    }

    /// Boxes Forge's EVM as a nested EVM.
    fn create_foundry_nested_evm<'db>(
        &self,
        db: &'db mut dyn DatabaseExt<Self>,
        evm_env: EvmEnv,
        chain_context: Self::Chain,
        inspector: &'db mut dyn FoundryInspectorExt<Self::FoundryContext<'db>>,
    ) -> NestedEvmFor<'db, Self> {
        Box::new(
            self.create_foundry_evm_with_inspector(db, evm_env, chain_context, inspector)
                .into_inner(),
        )
    }
}

/// Runs cheatcodes' nested calls and transactions, as stock Forge's Ethereum EVM does.
impl<'db, I: FoundryInspectorExt<Context<'db>>> NestedEvm for ArcologyRevmEvm<'db, I> {
    type Spec = SpecId;
    type Block = BlockEnv;
    type Tx = TxEnv;
    type Chain = ();
    type Journal = Journal<&'db mut dyn DatabaseExt<ArcologyEvmFactory>>;

    /// Returns the transaction environment.
    fn tx_mut(&mut self) -> &mut Self::Tx {
        self.ctx_mut().tx_mut()
    }

    /// Returns the journal's inner state.
    fn journal_inner_mut(&mut self) -> &mut JournaledState {
        &mut self.ctx_mut().journaled_state.inner
    }

    /// Returns the chain context.
    fn chain_mut(&mut self) -> &mut Self::Chain {
        &mut self.ctx_mut().chain
    }

    /// Returns the journal.
    fn journal_mut(&mut self) -> &mut Self::Journal {
        &mut self.ctx_mut().journaled_state
    }

    /// Runs one frame through the handler's execution loop.
    fn run_execution(&mut self, frame: FrameInput) -> Result<FrameResult, EVMError<DatabaseError>> {
        let mut handler = ArcologyEvmHandler::<I>::default();
        let memory =
            SharedMemory::new_with_buffer(self.ctx_ref().local().shared_memory_buffer().clone());
        let first_frame_input = FrameInit { depth: 0, memory, frame_input: frame };
        let mut frame_result = handler.inspect_run_exec_loop(self, first_frame_input)?;
        let mut parent_gas = GasTracker::new(
            frame_result.gas().limit(),
            frame_result.gas().remaining(),
            frame_result.gas().reservoir(),
        );
        handler.last_frame_result(self, &mut frame_result, &mut parent_gas)?;
        Ok(frame_result)
    }

    /// Runs a whole transaction.
    fn transact_raw(&mut self, tx: Self::Tx) -> eyre::Result<ResultAndState> {
        self.set_tx(tx);
        let result = ArcologyEvmHandler::<I>::default().inspect_run(self)?;
        Ok(ResultAndState::new(result, self.ctx.journaled_state.inner.state.clone()))
    }

    /// Returns the EVM environment.
    fn to_evm_env(&self) -> EvmEnv<Self::Spec, Self::Block> {
        self.ctx_ref().evm_clone()
    }
}

/// Forge's precompiles plus Arcology's hooks. Every call is its own joiner, as a lone call is on
/// chain; Multiprocessor jobs run on the engine's job runner over a copy of the active database.
#[allow(missing_debug_implementations)]
pub struct Precompiles {
    hooks: ArcologyPrecompiles,
    /// Whether the current transaction's unique IDs are seeded.
    seeded: bool,
}

/// Construction.
impl Precompiles {
    /// Wraps Forge's precompiles and installs Arcology's hooks beside them.
    pub fn new(precompiles: PrecompilesMap) -> Self {
        let mut hooks = ArcologyPrecompiles::new(precompiles);
        hooks.install(FACTORY.router()).expect("an Arcology hook address is a precompile");
        Self { hooks, seeded: false }
    }
}

/// Runs Arcology calls through the engine's provider, which passes every other call to Forge's.
impl<'db> PrecompileProvider<Context<'db>> for Precompiles {
    type Output = InterpreterResult;

    /// Called once at transaction start: forwards the spec and unseeds the unique IDs. Returns
    /// true, so revm warms Arcology's addresses too: Forge's journal starts with only its own
    /// precompiles.
    fn set_spec(&mut self, spec: SpecId) -> bool {
        self.seeded = false;
        PrecompileProvider::<Context<'db>>::set_spec(&mut self.hooks, spec);
        true
    }

    /// Before the transaction's first Arcology call, seeds its unique IDs with the hash of its
    /// caller, nonce, target, value and input, as Forge's transactions have no hash; before a
    /// Multiprocessor call, gives the jobs a copy of the active database and a job runner in the
    /// current block.
    fn run(
        &mut self,
        context: &mut Context<'db>,
        inputs: &CallInputs,
    ) -> Result<Option<InterpreterResult>, String> {
        let address = inputs.bytecode_address;
        if ApiAddress::from_repr(address[19]).is_some_and(|api| api.address() == address) {
            if !self.seeded {
                let tx = &context.tx;
                let to = match tx.kind() {
                    TxKind::Call(to) => to,
                    TxKind::Create => Address::ZERO,
                };
                self.hooks.uuids = Uuids::new(keccak256(
                    [
                        tx.caller().as_slice(),
                        &tx.nonce().to_be_bytes(),
                        to.as_slice(),
                        &tx.value().to_be_bytes::<32>(),
                        tx.input(),
                    ]
                    .concat(),
                ));
                self.seeded = true;
            }
            if address == ApiAddress::Multiprocessor.address() {
                self.hooks.parent = Some(context.journaled_state.database.arcology_parent());
                self.hooks.runner = Some(FACTORY.job_runner(
                    context.block.clone(),
                    context.cfg.chain_id,
                    POOL.clone(),
                ));
            }
        }
        self.hooks.run(context, inputs)
    }

    /// Returns Forge's and Arcology's addresses.
    fn warm_addresses(&self) -> &AddressSet {
        PrecompileProvider::<Context<'db>>::warm_addresses(&self.hooks)
    }
}
