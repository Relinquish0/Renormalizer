// Included by ttns.cu inside namespace reno. Shared operators and SVD kernels
// remain identical to the single-device engine.
struct TtnsDeviceExecutor {
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable ready,done;
    std::function<void(size_t)> task;
    std::exception_ptr failure;
    uint64_t generation=0;
    size_t finished=0;
    bool stop=false;
    explicit TtnsDeviceExecutor(size_t count) {
        try {
            for(size_t r=0;r<count;++r)threads.emplace_back([this,r] {
                uint64_t seen=0;
                for(;;) {
                    std::function<void(size_t)> fn;
                    {std::unique_lock<std::mutex> lock(mutex);
                     ready.wait(lock,[&]{return stop || seen!=generation;});
                     if(stop)return;seen=generation;fn=task;}
                    try {fn(r);} catch(...) {
                        std::lock_guard<std::mutex> lock(mutex);
                        if(!failure)failure=std::current_exception();
                    }
                    {std::lock_guard<std::mutex> lock(mutex);
                     if(++finished==threads.size())done.notify_one();}
                }
            });
        } catch(...) {
            {std::lock_guard<std::mutex> lock(mutex);stop=true;}ready.notify_all();
            for(auto &t:threads)t.join();throw;
        }
    }
    ~TtnsDeviceExecutor() {
        {std::lock_guard<std::mutex> lock(mutex);stop=true;}ready.notify_all();
        for(auto &t:threads)t.join();
    }
    void run(std::function<void(size_t)> fn) {
        {std::lock_guard<std::mutex> lock(mutex);task=std::move(fn);finished=0;failure=nullptr;++generation;}
        ready.notify_all();
        {std::unique_lock<std::mutex> lock(mutex);done.wait(lock,[&]{return finished==threads.size();});}
        if(failure)std::rethrow_exception(failure);
        task={};
    }
};

ShardedTtnsEngine::ShardedTtnsEngine(std::vector<Tensor> initial,size_t nodes,size_t count,size_t keep,
    std::vector<TtnsInstruction> code,std::vector<std::shared_ptr<Context>> ctx,
    std::vector<int> places,std::vector<int> homes)
    :contexts(std::move(ctx)),host_context(std::make_shared<Context>(-1)),registers(count),
     program(std::move(code)),owners(std::move(homes)),placement(std::move(places)),last_use(count,-1),
     generations(count,1),remote(count),workspaces(contexts.size()),svd_pools(contexts.size()),
     nsites(nodes),persistent(keep),immutable_end(initial.size()) {
    if(contexts.empty() || placement.empty() || owners.size()!=count || !nodes ||
       nodes%placement.size() || initial.size()<nodes || initial.size()>keep || keep>count)
        throw std::invalid_argument("invalid sharded TTNS storage/layout");
    std::vector<int> used(contexts.size());
    for(int r:owners)if(r<0 || size_t(r)>=contexts.size())throw std::invalid_argument("register device owner");
    for(int r:placement) {
        if(r<0 || size_t(r)>=contexts.size())throw std::invalid_argument("set device owner");
        ++used[r];
    }
    for(size_t r=0;r<contexts.size();++r) {
        if(!used[r] || contexts[r]->device<0)throw std::invalid_argument("empty/non-CUDA shard");
        for(size_t s=0;s<r;++s)if(contexts[s]->device==contexts[r]->device)
            throw std::invalid_argument("duplicate CUDA context in sharded sweep");
    }
    for(size_t i=0;i<initial.size();++i) {
        if(initial[i].dtype!=DType::c128 || initial[i].context()!=contexts[owners[i]])
            throw std::invalid_argument("initial register ownership/dtype");
        registers[i]=std::move(initial[i]);
    }
    for(size_t i=0;i<nodes;++i)if(owners[i]!=placement[i%placement.size()])
        throw std::invalid_argument("wavefunction set placement mismatch");
    for(size_t pc=0;pc<program.size();++pc) {
        const auto &op=program[pc];
        if(op.inputs.empty() || op.outputs.empty())throw std::invalid_argument("empty sharded instruction");
        for(auto id:op.inputs) {
            if(id<0 || size_t(id)>=count)throw std::invalid_argument("sharded input register");
            last_use[id]=int(pc);
        }
        for(auto id:op.outputs)
            if(id<0 || size_t(id)>=count || (size_t(id)>=nodes && size_t(id)<immutable_end))
                throw std::invalid_argument("sharded output register");
        if(op.kind=="coupled") {
            if(op.outputs.size()!=placement.size() || op.terms.empty())throw std::invalid_argument("coupled set count");
            for(size_t a=0;a<placement.size();++a)if(owners[op.outputs[a]]!=placement[a])
                throw std::invalid_argument("coupled output placement");
            for(const auto &term:op.terms) {
                if(term.target<0 || term.source<0 || size_t(std::max(term.target,term.source))>=placement.size() ||
                   term.inputs.empty() || term.inputs.back()!=op.outputs[term.source])
                    throw std::invalid_argument("coupled term source/target");
                for(auto id:term.inputs)if(std::find(op.inputs.begin(),op.inputs.end(),id)==op.inputs.end())
                    throw std::invalid_argument("coupled lifetime input omitted");
            }
        } else if(op.kind=="svd_many") {
            if(op.outputs.size()!=2*op.inputs.size())throw std::invalid_argument("sharded SVD arity");
            for(size_t i=0;i<op.inputs.size();++i)
                if(owners[op.inputs[i]]!=owners[op.outputs[2*i]] || owners[op.inputs[i]]!=owners[op.outputs[2*i+1]])
                    throw std::invalid_argument("SVD ownership changed");
        } else if(op.kind=="svd") {
            if(op.inputs.size()!=1 || op.outputs.size()!=2)throw std::invalid_argument("sharded SVD arity");
        } else if(op.kind!="contract" && op.kind!="transform" && op.kind!="conjugate")
            throw std::invalid_argument("unsupported sharded instruction");
    }
    peer_access.resize(contexts.size()*contexts.size());
    for(size_t r=0;r<contexts.size();++r)for(size_t s=0;s<contexts.size();++s)if(r!=s) {
        int capable=0;check(cudaDeviceCanAccessPeer(&capable,contexts[r]->device,contexts[s]->device),"query CUDA peer access");
        peer_access[r*contexts.size()+s]=capable;
        bool needed=false;
        for(const auto &op:program)if(op.kind=="coupled")for(const auto &term:op.terms)
            needed=needed || (placement[term.target]==int(r) && placement[term.source]==int(s));
        const char *transport=std::getenv("RENO_GPU_PEER_COPY");
        bool host=transport && std::string(transport)=="host";
        if(capable && needed && !host) {
            DeviceGuard guard(contexts[r]->device);
            auto status=cudaDeviceEnablePeerAccess(contexts[s]->device,0);
            if(status==cudaErrorPeerAccessAlreadyEnabled)cudaGetLastError();
            else check(status,"enable CUDA peer access");
        }
    }
    executor=std::make_unique<TtnsDeviceExecutor>(contexts.size());
}
ShardedTtnsEngine::~ShardedTtnsEngine() {try{fence();}catch(...){} }
void ShardedTtnsEngine::fence() const {for(auto &c:contexts)c->synchronize();}
Tensor ShardedTtnsEngine::on(int id,int rank) {
    if(!registers.at(id).storage)throw std::runtime_error("uninitialized sharded register");
    if(owners.at(id)==rank)return registers[id];
    auto &entry=remote[id][rank];
    if(!entry.value.storage || entry.generation!=generations[id]) {
        entry.value=registers[id].to(contexts.at(rank));entry.generation=generations[id];
    }
    return entry.value;
}
void ShardedTtnsEngine::publish(int id,Tensor value) {
    if(value.context()!=contexts[owners.at(id)])throw std::runtime_error("register published on wrong GPU");
    registers[id]=std::move(value);++generations[id];remote[id].clear();
}

struct ShardedTtnsHamiltonian {
    ShardedTtnsEngine &engine;
    std::vector<std::vector<int>> sets,sources;
    std::vector<int> local_index;
    std::vector<std::unique_ptr<TtnsCoupledOperator>> operators;
    Shape shape;
    ShardedTtnsHamiltonian(ShardedTtnsEngine &e,const TtnsInstruction &instruction)
        :engine(e),sets(e.contexts.size()),sources(e.contexts.size()),local_index(e.placement.size()),
         operators(e.contexts.size()),shape(e.registers.at(instruction.outputs.at(0)).shape) {
        for(size_t a=0;a<e.placement.size();++a) {
            int r=e.placement[a];local_index[a]=sets[r].size();sets[r].push_back(a);
            if(e.registers[instruction.outputs[a]].shape!=shape)throw std::invalid_argument("incompatible set shapes");
        }
        for(size_t r=0;r<sets.size();++r) {
            sources[r]=sets[r];
            for(const auto &term:instruction.terms)
                if(e.placement[term.target]==int(r) &&
                   std::find(sources[r].begin(),sources[r].end(),term.source)==sources[r].end())sources[r].push_back(term.source);
            Shape source_regs,output_regs;
            // A local operator needs only its live inputs, not a copy of the
            // entire tens-of-thousands-entry sweep register file on every GPU.
            std::vector<Tensor> values;std::map<int,int> slots;
            auto bind=[&](int id,bool numerical) {
                auto found=slots.find(id);
                if(found==slots.end()) {
                    int index=values.size();values.push_back(e.registers[id]);
                    found=slots.emplace(id,index).first;
                }
                if(numerical)values[found->second]=e.on(id,r);
                return found->second;
            };
            for(int a:sources[r])source_regs.push_back(bind(instruction.outputs[a],false));
            for(int a:sets[r])output_regs.push_back(bind(instruction.outputs[a],false));
            std::vector<TtnsInstruction::Term> definitions;
            for(auto term:instruction.terms)if(e.placement[term.target]==int(r)) {
                term.target=local_index[term.target];
                term.source=std::find(sources[r].begin(),sources[r].end(),term.source)-sources[r].begin();
                for(size_t i=0;i<term.inputs.size();++i)term.inputs[i]=bind(term.inputs[i],i+1<term.inputs.size());
                definitions.push_back(std::move(term));
            }
            operators[r]=std::make_unique<TtnsCoupledOperator>(definitions,values,source_regs,output_regs,e.batch_pairs);
        }
    }
    ~ShardedTtnsHamiltonian(){try{engine.fence();}catch(...){} }
    std::vector<Tensor> apply(const std::vector<Tensor> &input) {
        std::vector<Tensor> extended(input.size()),output(input.size());
        // Only boundary source sets are copied. Each source/destination pair
        // appears once, independent of how many Hamiltonian terms use it.
        for(size_t r=0;r<input.size();++r) {
            if(sources[r].size()==sets[r].size())extended[r]=input[r];
            else {
                extended[r]=Tensor(engine.contexts[r],operators[r]->source_shape,DType::c128);
                auto prefix=extended[r];prefix.shape[0]=sets[r].size();
                assign_scaled(prefix,input[r],1);
                for(size_t i=sets[r].size();i<sources[r].size();++i) {
                    int a=sources[r][i],from=engine.placement[a];
                    auto source=set_view(input[from],local_index[a],shape);
                    auto copy=source.to(engine.contexts[r]);
                    auto dest=set_view(extended[r],i,shape);assign_scaled(dest,copy,1);
                }
            }
        }
        engine.executor->run([&](size_t r){output[r]=operators[r]->apply(extended[r]);});
        return output;
    }
};

struct ShardedKrylovResult {std::vector<Tensor> values;int iterations;};
static ShardedKrylovResult sharded_lanczos(ShardedTtnsEngine &e,ShardedTtnsHamiltonian &op,
                                          const std::vector<Tensor> &input,double tau) {
    const size_t ranks=input.size();size_t n=0;for(auto &x:input)n+=x.size();
    std::vector<std::vector<Tensor>> basis(ranks);
    std::vector<double> partial(ranks),alpha,beta;
    auto global_norm=[&](const std::vector<Tensor> &x) {
        e.executor->run([&](size_t r){partial[r]=x[r].norm();});
        if(ranks==1)return partial[0];
        double square=0;for(double value:partial)square+=value*value;return std::sqrt(square);
    };
    double norm=global_norm(input);
    if(!(norm>0) || !std::isfinite(norm))throw std::runtime_error("invalid global Krylov norm");
    auto append=[&](const std::vector<Tensor> &x,double scale) {
        e.executor->run([&](size_t r) {
            Tensor out;
            if(e.reuse_workspace) {
                auto &cache=e.workspaces[r].basis;size_t j=basis[r].size();
                if(cache.size()<=j)cache.resize(j+1);
                out=scratch(cache[j],e.contexts[r],input[r].size(),DType::c128).reshape(input[r].shape);
            } else out=Tensor(e.contexts[r],input[r].shape,DType::c128);
            assign_scaled(out,x[r],scale);basis[r].push_back(out);
        });
    };
    append(input,1/norm);
    std::vector<Tensor> previous;
    for(size_t j=0;j<n;++j) {
        std::vector<Tensor> q(ranks);for(size_t r=0;r<ranks;++r)q[r]=basis[r][j];
        auto w=op.apply(q);
        e.executor->run([&](size_t r){partial[r]=w[r].dot(q[r]).real();});
        double a=0;for(double value:partial)a+=value;
        if(!std::isfinite(a))throw std::runtime_error("nonfinite global Krylov alpha");alpha.push_back(a);
        auto result=[&]() {
            auto weights=exponential_coefficients(alpha,beta,norm,Complex(0,tau));
            std::vector<Tensor> out(ranks);
            e.executor->run([&](size_t r){out[r]=project(basis[r],weights);});return out;
        };
        if(j==n-1)return {result(),int(j+1)};
        e.executor->run([&](size_t r){w[r].axpy(-a,q[r]);if(j)w[r].axpy(-beta[j-1],basis[r][j-1]);});
        double b=global_norm(w);if(!std::isfinite(b))throw std::runtime_error("nonfinite global Krylov beta");
        beta.push_back(b);
        // n is the GLOBAL dimension, never one GPU's local shard length.
        if(b<100*n*std::numeric_limits<double>::epsilon())return {result(),int(j+1)};
        if(j>3 && j%2==0) {
            auto value=result();bool close=!previous.empty();
            if(close) {
                std::vector<int> good(ranks);
                e.executor->run([&](size_t r){good[r]=allclose(previous[r],value[r],e.krylov_rtol,e.krylov_atol);});
                for(int accepted:good)close=close && accepted;
            }
            if(close)return {std::move(value),int(j+1)};
            previous=std::move(value);
        }
        append(w,1/b);
    }
    throw std::runtime_error("unreachable global Krylov dimension");
}

void ShardedTtnsEngine::step(double dt) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if(!std::isfinite(dt) || dt==0 || !python_lanczos || krylov_block_size<1 || svd_workers<1 ||
       !std::isfinite(krylov_rtol) || !std::isfinite(krylov_atol) || krylov_rtol<0 || krylov_atol<0)
        throw std::invalid_argument("sharded sweep requires valid reference Lanczos settings");
    std::vector<Tensor> backup(registers.begin(),registers.begin()+nsites);
    size_t trace_start=trace.size(),pc=0;
    try {
        for(;pc<program.size();++pc) {
            const auto &op=program[pc];
            if(op.kind=="coupled") {
                ShardedTtnsHamiltonian h(*this,op);
                std::vector<Tensor> banks(contexts.size());
                executor->run([&](size_t r) {
                    banks[r]=Tensor(contexts[r],h.operators[r]->bank_shape,DType::c128);
                    for(size_t i=0;i<h.sets[r].size();++i) {
                        auto out=set_view(banks[r],i,h.shape);assign_scaled(out,registers[op.outputs[h.sets[r][i]]],1);
                    }
                });
                auto result=sharded_lanczos(*this,h,banks,-op.sign*dt/2);fence();
                size_t total=0;
                for(size_t r=0;r<contexts.size();++r) {
                    total+=banks[r].size();
                    for(size_t i=0;i<h.sets[r].size();++i)
                        publish(op.outputs[h.sets[r][i]],set_view(result.values[r],i,h.shape));
                }
                if(total>INT_MAX)throw std::overflow_error("global local-vector trace dimension");
                trace.push_back({op.node,int(total),result.iterations,op.sign});
            } else if(op.kind=="svd_many" || op.kind=="svd") {
                std::vector<std::vector<Tensor>> inputs(contexts.size());
                std::vector<std::vector<size_t>> indices(contexts.size());
                for(size_t i=0;i<op.inputs.size();++i) {
                    int r=owners[op.inputs[i]];inputs[r].push_back(on(op.inputs[i],r));indices[r].push_back(i);
                }
                std::vector<std::vector<std::pair<Tensor,Tensor>>> result(contexts.size());
                executor->run([&](size_t r) {
                    if(!inputs[r].empty())result[r]=svd_split_many(inputs[r],svd_pools[r],svd_workers,
                                                                   reuse_workspace?&workspaces[r]:nullptr);
                });
                for(size_t r=0;r<contexts.size();++r)for(size_t i=0;i<indices[r].size();++i) {
                    size_t k=indices[r][i];publish(op.outputs[2*k],result[r][i].first);publish(op.outputs[2*k+1],result[r][i].second);
                }
            } else {
                int dest=op.outputs.at(0),r=owners[dest];std::vector<Tensor> inputs;
                for(auto id:op.inputs)inputs.push_back(on(id,r));
                Tensor value;
                if(op.kind=="conjugate")value=inputs[0].conjugate();
                else if(op.kind=="transform") {
                    value=op.permutation.empty()?inputs[0]:inputs[0].transpose(op.permutation);
                    if(!op.shape.empty())value=value.reshape(op.shape);
                } else value=execute_plan(inputs,op.plan);
                publish(dest,std::move(value));
            }
            for(auto id:op.inputs)if(size_t(id)>=immutable_end && last_use[id]==int(pc)) {
                registers[id]=Tensor();remote[id].clear();++generations[id];
            }
        }
        fence();
        for(size_t i=immutable_end;i<registers.size();++i) {registers[i]=Tensor();remote[i].clear();++generations[i];}
        ++steps;
    } catch(const std::exception &error) {
        try{fence();}catch(...){}
        for(size_t i=0;i<nsites;++i)publish(i,backup[i]);
        for(size_t i=immutable_end;i<registers.size();++i) {registers[i]=Tensor();remote[i].clear();++generations[i];}
        trace.resize(trace_start);
        throw std::runtime_error("sharded TTNS node="+std::to_string(pc<program.size()?program[pc].node:-1)+
            " instruction="+std::to_string(pc)+" dt="+std::to_string(dt)+": "+error.what());
    } catch(...) {
        try{fence();}catch(...){}
        for(size_t i=0;i<nsites;++i)publish(i,backup[i]);
        for(size_t i=immutable_end;i<registers.size();++i) {registers[i]=Tensor();remote[i].clear();++generations[i];}
        trace.resize(trace_start);throw;
    }
}
std::vector<Tensor> ShardedTtnsEngine::export_sites() const {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    std::vector<Tensor> out(nsites);
    executor->run([&](size_t r){for(size_t i=0;i<nsites;++i)if(owners[i]==int(r))out[i]=registers[i].clone();});
    fence();return out;
}
Tensor ShardedTtnsEngine::root_populations(size_t nset) const {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if(nset!=placement.size())throw std::invalid_argument("sharded root set count");
    std::vector<std::vector<double>> weights(contexts.size());
    executor->run([&](size_t r) {
        std::vector<Tensor> roots;for(size_t a=0;a<nset;++a)if(placement[a]==int(r))roots.push_back(registers[a]);
        auto value=root_population_values(roots,roots.size(),contexts[r]);
        weights[r].resize(roots.size());value.copy_to_host(weights[r].data());
    });
    Tensor out(host_context,{int64_t(nset)},DType::f64);std::vector<size_t> indices(contexts.size());
    auto *values=static_cast<double*>(out.data());
    for(size_t a=0;a<nset;++a)values[a]=weights[placement[a]][indices[placement[a]]++];
    return out;
}
