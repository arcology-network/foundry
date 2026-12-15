//! Arcology on evm2: the OP Stack EVM of the Arcology engine, with its concurrency hooks.

use super::{
    BackingDb, EvmEnv, FoundryDatabase, FoundryEvmExt, FoundryEvmFactory, FoundryEvmNetwork,
    FoundryExecutionHooks, FoundryTxConversion, FoundryTxResultExt, SendableExt, TxPayload,
    eth_envelope_from_any_rpc, with_eip7702_delegations,
};
use crate::edgecov;
use alloy_consensus::{TxEnvelope, transaction::Recovered};
use alloy_network::{AnyRpcTransaction, Ethereum};
use alloy_primitives::{Address, B256, Bytes, U256, keccak256};
use arcology::{
    execution::{
        self, ApiAddress, ArcologyPrecompiles, ArcologyTx, CallRouter, I256Handler, RuntimeHandler,
        SetHandler, U256Handler, Uuids,
    },
    store::{self, state::AccountInfo},
};
use evm2::{
    Evm, ExecutionConfig, PrecompileError, TxResult, Version,
    evm::{
        CacheDB, DynDatabase, PrewarmSet,
        precompile::{PrecompileOutput, PrecompileProvider},
    },
    interpreter::{GasTracker, Message},
    precompiles::{MovePrecompileError, PrecompileId},
    registry::TxRegistry,
};
use optimism_alloy::consensus::OpTxEnvelope;
use optimism_evm2::{
    OpEvmExt, OpEvmTypes, OpPrecompileCache, OpSpecId, OpTxResultExt, OpVersion, op_tx_registry,
};
use optimism_hardforks::{ForkCondition, OpChainHardforks, OpHardfork};
use parking_lot::Mutex;
use std::{
    cell::Cell,
    fmt::{self, Debug},
    sync::{Arc, LazyLock},
};

/// The engine's type family: OP's EVM running Arcology transactions.
type Types = OpEvmTypes<ArcologyTx>;

/// Arcology EVM network: Ethereum's RPC types, executed by the engine's OP EVM.
#[derive(Clone, Copy, Debug, Default)]
pub struct ArcologyEvmNetwork;

impl FoundryEvmNetwork for ArcologyEvmNetwork {
    type Network = Ethereum;
    type EvmFactory = ArcologyEvmFactory;
}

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

/// OP's precompiles of each spec, built once for every Forge EVM.
static PRECOMPILES: OpPrecompileCache<ArcologyTx> = OpPrecompileCache::new();

// SAFETY: `OpEvmExt` is `Send + Sync`, as asserted below, so clones share only thread-safe state.
unsafe impl SendableExt for OpEvmExt {}

const _: fn() = || {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<OpEvmExt>();
};

/// The OP EVM's state across transactions.
impl FoundryEvmExt<ArcologyTx> for OpEvmExt {
    /// Takes only the block-level L1 info from `ext`; the cached L1 cost describes the running
    /// transaction.
    fn replace_while_executing(&mut self, ext: Self) {
        self.l1_block_info = ext.l1_block_info;
    }
}

/// The OP EVM's transaction outcome flags.
impl FoundryTxResultExt for OpTxResultExt {
    /// Whether a deposit failed and kept only its mint and nonce bump.
    fn is_failed_deposit(&self) -> bool {
        self.failed_deposit.is_some()
    }
}

/// No network state outside execution.
impl FoundryExecutionHooks for Types {}

/// Converts Ethereum transactions into Arcology transactions.
impl FoundryTxConversion<Ethereum> for Types {
    /// Re-wraps the signed envelope as OP's; the OP Stack has no blob transactions.
    fn evm_tx(
        envelope: TxEnvelope,
        sender: Address,
        _payload: TxPayload,
    ) -> eyre::Result<Recovered<ArcologyTx>> {
        let envelope = match envelope {
            TxEnvelope::Legacy(tx) => OpTxEnvelope::Legacy(tx),
            TxEnvelope::Eip2930(tx) => OpTxEnvelope::Eip2930(tx),
            TxEnvelope::Eip1559(tx) => OpTxEnvelope::Eip1559(tx),
            TxEnvelope::Eip7702(tx) => OpTxEnvelope::Eip7702(tx),
            TxEnvelope::Eip4844(_) => eyre::bail!("Arcology does not support blob transactions"),
        };
        Ok(Recovered::new_unchecked(ArcologyTx::from(envelope), sender))
    }

    /// Reads an RPC transaction as an Ethereum envelope.
    fn envelope_from_any_rpc(tx: &AnyRpcTransaction) -> eyre::Result<TxEnvelope> {
        eth_envelope_from_any_rpc(tx, "ArcologyTx")
    }
}

/// Builds Forge's Arcology EVMs, configured with a handle to the database each one is built on.
#[derive(Clone, Default)]
pub struct ArcologyEvmFactory {
    /// The database an EVM is built on, read below its overlay by the Multiprocessor's jobs.
    backing: Option<Arc<dyn BackingDb>>,
}

/// Shows only whether a database handle is held.
impl Debug for ArcologyEvmFactory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArcologyEvmFactory").field("backing", &self.backing.is_some()).finish()
    }
}

/// OP's EVM configuration, with Arcology's hooks beside OP's precompiles.
impl FoundryEvmFactory for ArcologyEvmFactory {
    type Types = Types;

    /// OP's runtime version of `spec`.
    fn version(&self, spec: OpSpecId, chain_id: u64) -> Version {
        with_eip7702_delegations(*OpVersion::new(spec, chain_id).version())
    }

    /// The base opcode table of `spec`, with Foundry's instrumentation opcodes.
    fn execution_config(&self, spec: OpSpecId, version: Version) -> ExecutionConfig<Types> {
        edgecov::execution_config(spec, version)
    }

    /// OP's transaction handlers of `spec`.
    fn tx_registry(&self, spec: OpSpecId) -> TxRegistry<Types, TxResult<Types>> {
        op_tx_registry(spec)
    }

    /// OP's precompiles of the spec with Arcology's hooks, reading this factory's database.
    fn precompiles(
        &self,
        env: &EvmEnv<Types>,
        _ext: &OpEvmExt,
    ) -> Box<dyn PrecompileProvider<Types>> {
        let mut hooks = ArcologyPrecompiles::new(PRECOMPILES.get(env.spec));
        hooks.install(FACTORY.router()).expect("an Arcology hook address is an OP precompile");
        Box::new(Precompiles { hooks, backing: self.backing.clone(), seeded: Cell::new(false) })
    }

    /// Keeps a handle to `db` for the Multiprocessor's jobs.
    fn configure_for<D: FoundryDatabase + ?Sized>(&self, db: &D, _env: &EvmEnv<Types>) -> Self {
        Self { backing: db.try_clone_backing().map(Arc::from) }
    }
}

/// OP's precompiles plus Arcology's hooks. Every call is its own joiner, as a lone call is on
/// chain; Multiprocessor jobs run on the engine's job runner over the state below the calling
/// transaction.
#[allow(missing_debug_implementations)]
pub struct Precompiles {
    hooks: ArcologyPrecompiles,
    /// The database the EVM was built on, below its overlay.
    backing: Option<Arc<dyn BackingDb>>,
    /// Whether the running transaction's unique IDs are seeded.
    seeded: Cell<bool>,
}

/// Runs Arcology calls through the engine's provider, which passes every other call to OP's.
impl PrecompileProvider<Types> for Precompiles {
    /// OP's and Arcology's addresses.
    fn addresses(&self) -> Vec<Address> {
        self.hooks.addresses()
    }

    /// Called once at transaction start: warms OP's and Arcology's addresses and unseeds the
    /// unique IDs.
    fn warm_addresses(&self, warm: &mut PrewarmSet) {
        self.seeded.set(false);
        self.hooks.warm_addresses(warm);
    }

    /// OP's precompiles.
    fn precompile_ids(&self) -> Vec<(Address, PrecompileId)> {
        self.hooks.precompile_ids()
    }

    /// Whether `address` is OP's precompile or Arcology's.
    fn contains(&self, address: &Address) -> bool {
        self.hooks.contains(address)
    }

    /// Moves OP's precompiles.
    fn move_precompiles(
        &mut self,
        moves: &[(Address, Address)],
    ) -> Result<(), MovePrecompileError> {
        self.hooks.move_precompiles(moves)
    }

    /// Before the transaction's first Arcology call, seeds its unique IDs with the hash of its
    /// origin and the origin's nonce, as Forge's transactions have no hash and evm2 shows a
    /// precompile no transaction; before a Multiprocessor call, gives the jobs the EVM's overlay
    /// over its database and a job runner in the current block.
    fn execute(
        &mut self,
        evm: &mut Evm<'_, Types>,
        message: &Message<Types>,
        gas: &mut GasTracker,
    ) -> Option<Result<PrecompileOutput, PrecompileError>> {
        let address = message.call_target;
        if ApiAddress::from_repr(address[19]).is_some_and(|api| api.address() == address) {
            if !self.seeded.get() {
                let origin = evm.tx_env().origin;
                let nonce = match evm.state_mut().account(&origin) {
                    Ok(account) => account.nonce(),
                    Err(error) => {
                        return Some(Err(PrecompileError::Fatal(error.to_string().into())));
                    }
                };
                self.hooks.uuids =
                    Uuids::new(keccak256([origin.as_slice(), &nonce.to_be_bytes()].concat()));
                self.seeded.set(true);
            }
            if address == ApiAddress::Multiprocessor.address() {
                self.hooks.parent = self.backing.as_ref().map(|backing| {
                    let mut db = CacheDB::new(backing.clone_backing());
                    db.cache = evm.overlay_db().cache.clone();
                    execution::parent(Parent(Mutex::new(db)))
                });
                self.hooks.runner = Some(FACTORY.job_runner(
                    hardforks(evm.config_spec_id()),
                    *evm.block(),
                    evm.version().chain_id,
                    POOL.clone(),
                ));
            }
        }
        self.hooks.execute(evm, message, gas)
    }
}

/// OP's hardforks through `spec`, active from genesis, for the Multiprocessor's job runner.
fn hardforks(spec: OpSpecId) -> OpChainHardforks {
    // `OpHardfork::VARIANTS` and `OpSpecId::ALL` list the same forks, oldest first.
    OpChainHardforks::new(
        OpHardfork::VARIANTS.iter().zip(OpSpecId::ALL).filter(|(_, s)| *s <= spec).map(
            |(&fork, _)| {
                let condition = match fork {
                    OpHardfork::Bedrock => ForkCondition::Block(0),
                    _ => ForkCondition::Timestamp(0),
                };
                (fork, condition)
            },
        ),
    )
}

/// The state below a calling transaction, read by its Multiprocessor jobs: the EVM's overlay over
/// a handle to the database the EVM was built on.
struct Parent(Mutex<CacheDB<Box<dyn BackingDb>>>);

/// Shows no state.
impl Debug for Parent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Parent").finish_non_exhaustive()
    }
}

/// Reads the overlay, then the database.
impl store::Database for Parent {
    fn account(&self, address: Address) -> Result<Option<AccountInfo>, store::Error> {
        let info = self.0.lock().get_account(&address).map_err(store::Error::database)?;
        Ok(info.as_ref().map(AccountInfo::from))
    }

    fn code(&self, code_hash: B256) -> Result<Bytes, store::Error> {
        let code = self.0.lock().get_code_by_hash(&code_hash).map_err(store::Error::database)?;
        Ok(code.original_bytes())
    }

    fn slot(&self, address: Address, key: U256) -> Result<U256, store::Error> {
        self.0.lock().get_storage(&address, &key).map_err(store::Error::database)
    }

    fn block_hash(&self, number: u64) -> Result<B256, store::Error> {
        self.0.lock().get_block_hash(&U256::from(number)).map_err(store::Error::database)
    }
}
