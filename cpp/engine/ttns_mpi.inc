// Included inside reno, only when RENO_BUILD_MPI_ENGINE is enabled.
static bool owns_mpi_runtime=false;
static void mpi_check(int status,const char *where) {
    if(status==MPI_SUCCESS)return;
    char text[MPI_MAX_ERROR_STRING];int length=0;MPI_Error_string(status,text,&length);
    throw std::runtime_error(std::string(where)+": "+std::string(text,length));
}
std::pair<int,int> mpi_initialize() {
    int initialized=0,finalized=0;MPI_Initialized(&initialized);MPI_Finalized(&finalized);
    if(finalized)throw std::runtime_error("MPI was already finalized");
    if(!initialized) {
        int provided=0;mpi_check(MPI_Init_thread(nullptr,nullptr,MPI_THREAD_FUNNELED,&provided),"MPI init");
        owns_mpi_runtime=true;
    }
    int rank=0,size=0;MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);
    return {rank,size};
}
void mpi_finalize() {
    int initialized=0,finalized=0;MPI_Initialized(&initialized);MPI_Finalized(&finalized);
    if(owns_mpi_runtime && initialized && !finalized)MPI_Finalize();
}
void mpi_agree_error(std::string message) {
    auto info=mpi_initialize();int rank=info.first,size=info.second;
    int local=message.empty()?size:rank,first=size;
    mpi_check(MPI_Allreduce(&local,&first,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD),"MPI setup agreement");
    if(first==size)return;
    int length=rank==first?int(std::min<size_t>(message.size(),4096)):0;
    MPI_Bcast(&length,1,MPI_INT,first,MPI_COMM_WORLD);message.resize(length);
    MPI_Bcast(message.data(),length,MPI_CHAR,first,MPI_COMM_WORLD);
    throw std::runtime_error("MPI rank "+std::to_string(first)+": "+message);
}
std::string mpi_broadcast_string(std::string value) {
    auto info=mpi_initialize();uint64_t n=info.first==0?value.size():0;
    mpi_check(MPI_Bcast(&n,1,MPI_UINT64_T,0,MPI_COMM_WORLD),"MPI metadata size");
    value.resize(n);
    for(size_t offset=0;offset<n;) {
        int count=int(std::min<uint64_t>(n-offset,64*1024*1024));
        mpi_check(MPI_Bcast(value.data()+offset,count,MPI_BYTE,0,MPI_COMM_WORLD),"MPI metadata");offset+=count;
    }return value;
}
void MpiHostTtnsEngine::checked(const std::function<void()> &work) {
    std::string message=pending_error;
    try{if(message.empty())work();}catch(const std::exception &error){message=error.what();}
    catch(...){message="unknown local exception";}
    int local=message.empty()?size:rank,first=size;
    mpi_check(MPI_Allreduce(&local,&first,1,MPI_INT,MPI_MIN,comm),"MPI error agreement");
    if(first==size)return;
    int length=rank==first?int(std::min<size_t>(message.size(),4096)):0;
    mpi_check(MPI_Bcast(&length,1,MPI_INT,first,comm),"MPI error length");
    message.resize(length);mpi_check(MPI_Bcast(message.data(),length,MPI_CHAR,first,comm),"MPI error text");
    throw std::runtime_error("MPI rank "+std::to_string(first)+": "+message);
}
MpiHostTtnsEngine::MpiHostTtnsEngine(std::vector<Tensor> initial,Shape ids,std::vector<Shape> layout,
    size_t sites,size_t immutable,std::vector<TtnsInstruction> code,std::vector<int> homes,
    std::vector<int> places,std::shared_ptr<Context> host,std::shared_ptr<Context> compute)
    :host_context(std::move(host)),compute_context(std::move(compute)),registers(layout.size()),
     shapes(std::move(layout)),owners(std::move(homes)),placement(std::move(places)),
     last_use(shapes.size(),-1),program(std::move(code)),nsites(sites),immutable_end(immutable) {
    auto info=mpi_initialize();rank=info.first;size=info.second;
    persistent_env_end=immutable_end;
    mpi_check(MPI_Comm_dup(MPI_COMM_WORLD,&comm),"MPI duplicate communicator");
    MPI_Comm_set_errhandler(comm,MPI_ERRORS_RETURN);
    try {
        checked([&] {
            if(host_context->device!=-1 || owners.size()!=shapes.size() || ids.size()!=initial.size() ||
               placement.empty() || !nsites || nsites%placement.size() || nsites>immutable_end || immutable_end>shapes.size())
                throw std::invalid_argument("MPI host storage/layout mismatch");
            std::vector<int> counts(size);
            for(int r:placement){if(r<0 || r>=size)throw std::invalid_argument("MPI set placement");++counts[r];}
            if(std::find(counts.begin(),counts.end(),0)!=counts.end())throw std::invalid_argument("empty MPI shard");
            for(int r:owners)if(r<0 || r>=size)throw std::invalid_argument("MPI register owner");
            for(size_t i=0;i<nsites;++i)if(owners[i]!=placement[i%placement.size()])
                throw std::invalid_argument("MPI wavefunction ownership mismatch");
            for(size_t i=0;i<ids.size();++i) {
                int id=ids[i];
                if(id<0 || size_t(id)>=immutable_end || owners[id]!=rank || registers[id].storage ||
                   initial[i].context()!=host_context || initial[i].dtype!=DType::c128 || initial[i].shape!=shapes[id])
                    throw std::invalid_argument("invalid owned host initial register");
                registers[id]=std::move(initial[i]);
            }
            for(size_t i=0;i<immutable_end;++i)if(owners[i]==rank && !registers[i].storage)
                throw std::invalid_argument("missing owned initial tensor");
            for(size_t pc=0;pc<program.size();++pc) {
                const auto &op=program[pc];
                if(op.inputs.empty() || op.outputs.empty())throw std::invalid_argument("empty MPI instruction");
                for(auto id:op.inputs) {
                    if(id<0 || size_t(id)>=shapes.size())throw std::invalid_argument("MPI input id");
                    last_use[id]=pc;
                }
                for(auto id:op.outputs)if(id<0 || size_t(id)>=shapes.size() ||
                    (size_t(id)>=nsites && size_t(id)<immutable_end))throw std::invalid_argument("MPI output id");
                if(op.kind=="coupled") {
                    if(op.outputs.size()!=placement.size())throw std::invalid_argument("MPI coupled set count");
                    for(size_t a=0;a<placement.size();++a)if(owners[op.outputs[a]]!=placement[a] ||
                        shapes[op.outputs[a]]!=shapes[op.outputs[0]])throw std::invalid_argument("MPI coupled shape/owner");
                    for(const auto &term:op.terms)if(term.target<0 || term.source<0 ||
                        size_t(std::max(term.target,term.source))>=placement.size() || term.inputs.empty() ||
                        term.inputs.back()!=op.outputs[term.source])throw std::invalid_argument("MPI coupled term");
                } else if(op.kind=="svd_many" || op.kind=="svd" || op.kind=="qr_many") {
                    if(op.outputs.size()!=2*op.inputs.size())throw std::invalid_argument("MPI SVD arity");
                    for(size_t i=0;i<op.inputs.size();++i)if(owners[op.inputs[i]]!=owners[op.outputs[2*i]] ||
                        owners[op.inputs[i]]!=owners[op.outputs[2*i+1]])throw std::invalid_argument("MPI SVD ownership");
                } else if(op.kind!="contract" && op.kind!="transform" && op.kind!="conjugate" && op.kind!="begin_sweep")
                    throw std::invalid_argument("MPI unsupported instruction");
            }
        });
        // Reject mismatched rank programs before entering point-to-point phases.
        uint64_t hash=1469598103934665603ULL;
        auto mix=[&](uint64_t x){hash=(hash^x)*1099511628211ULL;};
        for(const auto &s:shapes){mix(s.size());for(auto d:s)mix(d);}
        for(int r:owners)mix(r);for(int r:placement)mix(r);
        for(const auto &op:program) {
            for(char c:op.kind)mix(c);mix(op.node);mix(op.sign);
            for(auto d:op.shape)mix(d);for(auto d:op.permutation)mix(d);
            auto plan_hash=[&](const std::vector<ReferenceStep> &p) {
                for(const auto &s:p){mix(s.left);mix(s.right);for(auto d:s.left_axes)mix(d);mix(-1);
                    for(auto d:s.right_axes)mix(d);mix(-2);for(auto d:s.permutation)mix(d);mix(-3);}
            };
            plan_hash(op.plan);mix(op.inputs.size());for(auto id:op.inputs)mix(id);
            mix(op.outputs.size());for(auto id:op.outputs)mix(id);
            for(const auto &t:op.terms){mix(t.target);mix(t.source);for(auto id:t.inputs)mix(id);plan_hash(t.plan);}
        }
        uint64_t low=0,high=0;MPI_Allreduce(&hash,&low,1,MPI_UINT64_T,MPI_MIN,comm);
        MPI_Allreduce(&hash,&high,1,MPI_UINT64_T,MPI_MAX,comm);
        if(low!=high)throw std::invalid_argument("MPI ranks compiled different layouts/programs");
    } catch(...) {MPI_Comm_free(&comm);throw;}
}
MpiHostTtnsEngine::~MpiHostTtnsEngine() {
    int finalized=0;MPI_Finalized(&finalized);if(!finalized && comm!=MPI_COMM_NULL)MPI_Comm_free(&comm);
}
// Only sender and target allocate the host transfer; no replicated wave bank.
Tensor MpiHostTtnsEngine::fetch(int id,int target) {
    int source=owners.at(id);Tensor value;
    checked([&] {
        if(rank==source) {
            if(!registers[id].storage)throw std::runtime_error("uninitialized MPI register");
            value=registers[id].packed();
        } else if(rank==target)value=Tensor(host_context,shapes[id],DType::c128);
    });
    if(source==target)return value;
    size_t bytes=product(shapes[id])*16;
    for(size_t offset=0;offset<bytes;) {
        int count=int(std::min<size_t>(bytes-offset,64*1024*1024));
        if(rank==source)mpi_check(MPI_Send(static_cast<char*>(value.data())+offset,count,MPI_BYTE,target,0,comm),"MPI tensor send");
        if(rank==target)mpi_check(MPI_Recv(static_cast<char*>(value.data())+offset,count,MPI_BYTE,source,0,comm,MPI_STATUS_IGNORE),"MPI tensor receive");
        offset+=count;
    }
    if(rank==source)halo_sent_bytes+=bytes;if(rank==target)halo_received_bytes+=bytes;
    return rank==target?value:Tensor();
}
void MpiHostTtnsEngine::publish(int id,Tensor value) {
    if(owners.at(id)!=rank || value.context()!=host_context || value.shape!=shapes[id])
        throw std::runtime_error("MPI host publication ownership/layout");
    // States feed several environments/Hamiltonian pairs. Materialize a
    // permutation once here instead of repacking it on every subsequent read.
    registers[id]=size_t(id)<nsites?value.packed():std::move(value);
}
struct MpiHostHamiltonian {
    MpiHostTtnsEngine &e;
    Shape shape;
    std::vector<std::vector<int>> sets,sources;
    std::vector<int> local_index;
    std::unique_ptr<TtnsCoupledOperator> op;
    MpiHostHamiltonian(MpiHostTtnsEngine &engine,const TtnsInstruction &instruction,const Tensor &bank)
        :e(engine),shape(e.shapes[instruction.outputs[0]]),sets(e.size),sources(e.size),local_index(e.placement.size()) {
        for(size_t a=0;a<e.placement.size();++a){int r=e.placement[a];local_index[a]=sets[r].size();sets[r].push_back(a);}
        sources=sets;
        for(const auto &t:instruction.terms) {
            int r=e.placement[t.target];auto &s=sources[r];
            if(std::find(s.begin(),s.end(),t.source)==s.end())s.push_back(t.source);
        }
        std::map<int,Tensor> constants;std::set<std::pair<int,int>> visited;
        for(const auto &t:instruction.terms)for(size_t k=0;k+1<t.inputs.size();++k) {
            int id=t.inputs[k],target=e.placement[t.target];
            if(!visited.insert({id,target}).second)continue;
            auto host=e.fetch(id,target);
            e.checked([&]{if(e.rank==target)constants[id]=host.to(e.compute_context);});
        }
        e.checked([&] {
            size_t bytes=0;for(const auto &c:constants)bytes+=c.second.storage->capacity;
            e.staged_constants_peak_bytes=std::max(e.staged_constants_peak_bytes,bytes);
            std::vector<Tensor> values;std::map<int,int> slots;Shape src,dst;
            auto bind=[&](int id,bool dynamic) {
                if(!slots.count(id)){slots[id]=values.size();values.push_back(dynamic?set_view(bank,0,shape):constants.at(id));}
                return slots.at(id);
            };
            for(int a:sources[e.rank])src.push_back(bind(instruction.outputs[a],true));
            for(int a:sets[e.rank])dst.push_back(bind(instruction.outputs[a],true));
            std::vector<TtnsInstruction::Term> definitions;
            for(auto t:instruction.terms)if(e.placement[t.target]==e.rank) {
                t.target=local_index[t.target];t.source=std::find(sources[e.rank].begin(),sources[e.rank].end(),t.source)-sources[e.rank].begin();
                for(size_t i=0;i<t.inputs.size();++i)t.inputs[i]=bind(t.inputs[i],i+1==t.inputs.size());
                definitions.push_back(std::move(t));
            }
            op=std::make_unique<TtnsCoupledOperator>(definitions,values,src,dst,e.batch_pairs);
        });
    }
    ~MpiHostHamiltonian(){try{e.compute_context->synchronize();}catch(...){} }
    Tensor apply(const Tensor &input) {
        struct Message {int source,target,set;Tensor buffer;};std::vector<Message> messages;
        for(int r=0;r<e.size;++r)for(size_t i=sets[r].size();i<sources[r].size();++i) {
            int a=sources[r][i];messages.push_back({e.placement[a],r,a,Tensor()});
        }
        e.checked([&] {
            for(auto &m:messages) {
                if(e.rank==m.source)m.buffer=set_view(input,local_index[m.set],shape).to(e.host_context);
                else if(e.rank==m.target)m.buffer=Tensor(e.host_context,shape,DType::c128);
            }
        });
        size_t bytes=product(shape)*16;
        for(auto &m:messages)for(size_t offset=0;offset<bytes;) {
            int count=int(std::min<size_t>(bytes-offset,64*1024*1024));
            if(e.rank==m.source)mpi_check(MPI_Send(static_cast<char*>(m.buffer.data())+offset,count,MPI_BYTE,m.target,1,e.comm),"MPI halo send");
            if(e.rank==m.target)mpi_check(MPI_Recv(static_cast<char*>(m.buffer.data())+offset,count,MPI_BYTE,m.source,1,e.comm,MPI_STATUS_IGNORE),"MPI halo receive");
            offset+=count;
        }
        Tensor output;
        e.checked([&] {
            for(const auto &m:messages)if(e.rank==m.source)e.halo_sent_bytes+=bytes;
            Tensor x=input;
            if(sources[e.rank].size()!=sets[e.rank].size()) {
                x=Tensor(e.compute_context,op->source_shape,DType::c128);
                auto prefix=x;prefix.shape[0]=sets[e.rank].size();assign_scaled(prefix,input,1);
                for(auto &m:messages) {
                    if(e.rank!=m.target)continue;
                    e.halo_received_bytes+=bytes;
                    size_t slot=std::find(sources[e.rank].begin(),sources[e.rank].end(),m.set)-sources[e.rank].begin();
                    auto dest=set_view(x,slot,shape);auto value=m.buffer.to(e.compute_context);assign_scaled(dest,value,1);
                }
            }
            output=op->apply(x);
            if(e.hamiltonian_shift)output.axpy(-e.hamiltonian_shift,input);
            e.compute_context->synchronize();
        });return output;
    }
};
void MpiHostTtnsEngine::coupled(const TtnsInstruction &instruction,double dt) {
    const auto shape=shapes[instruction.outputs[0]];std::vector<int> mine;
    for(size_t a=0;a<placement.size();++a)if(placement[a]==rank)mine.push_back(a);
    Shape bank_shape=shape;bank_shape.insert(bank_shape.begin(),mine.size());Tensor bank;
    checked([&] {
        bank=Tensor(compute_context,bank_shape,DType::c128);
        local_vector_peak_bytes=std::max(local_vector_peak_bytes,bank.storage->capacity);
        for(size_t i=0;i<mine.size();++i) {
            auto value=registers[instruction.outputs[mine[i]]].to(compute_context);
            auto dest=set_view(bank,i,shape);assign_scaled(dest,value,1);
        }
        compute_context->synchronize();
    });
    MpiHostHamiltonian h(*this,instruction,bank);
    size_t n=product(shape)*placement.size();
    auto global_norm=[&](const Tensor &value) {
        double local=0,total=0;checked([&]{double x=value.norm();local=x*x;});
        mpi_check(MPI_Allreduce(&local,&total,1,MPI_DOUBLE,MPI_SUM,comm),"MPI global norm");return std::sqrt(total);
    };
    double norm=global_norm(bank);checked([&]{if(!(norm>0) || !std::isfinite(norm))throw std::runtime_error("invalid global norm");});
    std::vector<Tensor> basis,chunks;size_t capacity=0;
    std::vector<double> alpha,beta;Tensor previous,result;
    auto append=[&](const Tensor &value,double scale) {
        checked([&]{
            if(basis_chunk_size>0) {
                size_t j=basis.size();
                if(j==capacity){size_t grow=std::min<size_t>(basis_chunk_size,n-capacity);
                    chunks.emplace_back(compute_context,Shape{int64_t(grow),int64_t(bank.size())},DType::c128);capacity+=grow;}
                size_t begin=capacity-chunks.back().shape[0];
                auto row=set_view(chunks.back(),j-begin,bank_shape);assign_scaled(row,value,scale);basis.push_back(row);
            } else basis.push_back(value.scaled(scale));
            size_t bytes=0;
            for(const auto &v:(basis_chunk_size>0?chunks:basis))bytes+=v.storage->capacity;
            basis_peak_bytes=std::max(basis_peak_bytes,bytes);});
    };
    append(bank,1/norm);int iterations=0;
    for(size_t j=0;j<n;++j) {
        auto w=h.apply(basis[j]);double local=0,a=0;
        checked([&]{local=w.dot(basis[j]).real();});
        mpi_check(MPI_Allreduce(&local,&a,1,MPI_DOUBLE,MPI_SUM,comm),"MPI global alpha");
        checked([&]{if(!std::isfinite(a))throw std::runtime_error("nonfinite global alpha");});alpha.push_back(a);
        auto project_result=[&] {
            std::vector<Complex> weights(alpha.size());
            checked([&]{if(rank==0)weights=exponential_coefficients(alpha,beta,norm,Complex(0,-instruction.sign*dt/2));});
            mpi_check(MPI_Bcast(weights.data(),int(weights.size()*sizeof(Complex)),MPI_BYTE,0,comm),"MPI exponential weights");
            Tensor value;checked([&]{value=project(basis,weights);});return value;
        };
        if(j==n-1){result=project_result();iterations=j+1;break;}
        checked([&]{w.axpy(-a,basis[j]);if(j)w.axpy(-beta[j-1],basis[j-1]);});
        double b=global_norm(w);checked([&]{if(!std::isfinite(b))throw std::runtime_error("nonfinite global beta");});beta.push_back(b);
        if(b<100*n*std::numeric_limits<double>::epsilon()){result=project_result();iterations=j+1;break;}
        if(j>3 && j%2==0) {
            auto value=project_result();int good=0,all=0;
            checked([&]{good=previous.storage && allclose(previous,value,krylov_rtol,krylov_atol);});
            mpi_check(MPI_Allreduce(&good,&all,1,MPI_INT,MPI_MIN,comm),"MPI global convergence");
            if(all){result=std::move(value);iterations=j+1;break;}previous=std::move(value);
        }
        append(w,1/b);
    }
    checked([&] {
        if(!iterations || n>INT_MAX)throw std::runtime_error("invalid MPI Krylov result");
        // One host bank, with per-set views, avoids duplicate host transfers.
        auto host=result.to(host_context);
        for(size_t i=0;i<mine.size();++i)publish(instruction.outputs[mine[i]],set_view(host,i,shape));
    });
    trace.push_back({instruction.node,int(n),iterations,instruction.sign});
}
void MpiHostTtnsEngine::step(double dt) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    pending_error.clear();
    size_t body=0,keep=cache_environments?persistent_env_end:immutable_end;
    checked([&]{if(failed || !std::isfinite(dt) || dt==0 || krylov_rtol<0 || krylov_atol<0 ||
        !std::isfinite(krylov_rtol) || !std::isfinite(krylov_atol) || !std::isfinite(hamiltonian_shift) ||
        basis_chunk_size<0 || keep<immutable_end || keep>registers.size() || svd_workers<1)
            throw std::invalid_argument("MPI timestep/settings or consumed failed state");
        if(cache_environments){while(body<program.size() && program[body].kind!="begin_sweep")++body;
            if(body==program.size())throw std::invalid_argument("environment cache requires an explicit MPS sweep boundary");}});
    double settings[10]={dt,krylov_rtol,krylov_atol,hamiltonian_shift,double(basis_chunk_size),double(keep),
        double(cache_environments),double(transactional),double(normalize_roots),double(environment_valid)},low[10],high[10];
    MPI_Allreduce(settings,low,10,MPI_DOUBLE,MPI_MIN,comm);MPI_Allreduce(settings,high,10,MPI_DOUBLE,MPI_MAX,comm);
    for(int i=0;i<10;++i)if(low[i]!=high[i])throw std::invalid_argument("MPI ranks supplied different execution settings");
    std::vector<Tensor> backup;if(transactional)backup.assign(registers.begin(),registers.begin()+nsites);
    size_t trace_start=trace.size(),pc=cache_environments && environment_valid?body:0;
    try {
        for(;pc<program.size();++pc) {
            const auto &op=program[pc];
            if(op.kind=="begin_sweep")continue;
            if(op.kind=="coupled")coupled(op,dt);
            else if(op.kind=="svd" || op.kind=="svd_many" || op.kind=="qr_many") {
                checked([&] {
                    std::vector<Tensor> input;std::vector<size_t> ids;
                    for(size_t i=0;i<op.inputs.size();++i)if(owners[op.inputs[i]]==rank) {
                        input.push_back(registers[op.inputs[i]].to(compute_context));ids.push_back(i);
                    }
                    if(!input.empty()) {
                        auto results=op.kind=="qr_many"?qr_split_many(input,workspace):svd_split_many(input,svd_pool,svd_workers,&workspace);
                        for(size_t i=0;i<ids.size();++i) {
                            publish(op.outputs[2*ids[i]],results[i].first.to(host_context));
                            publish(op.outputs[2*ids[i]+1],results[i].second.to(host_context));
                        }
                    }
                });
            } else {
                int dest=op.outputs[0],target=owners[dest];
                auto execute=[&](const std::vector<Tensor> &host_input) {
                    Tensor value;
                    if(op.kind=="transform") {
                        value=op.permutation.empty()?host_input[0]:host_input[0].transpose(op.permutation);
                        if(!op.shape.empty())value=value.reshape(op.shape);
                    } else {
                        std::vector<Tensor> input;for(auto &v:host_input)input.push_back(v.to(compute_context));
                        value=op.kind=="conjugate"?input[0].conjugate():execute_plan(input,op.plan);
                        value=value.to(host_context);
                    }
                    publish(dest,std::move(value));
                };
                bool remote_input=false;for(auto id:op.inputs)remote_input=remote_input || owners[id]!=target;
                if(remote_input) {
                    std::vector<Tensor> input;for(auto id:op.inputs)input.push_back(fetch(id,target));
                    checked([&]{if(rank==target)execute(input);});
                } else if(rank==target && pending_error.empty()) {
                    // Independent owned-row updates run concurrently on MPI
                    // peers. Latch local failures until the next common
                    // transfer/solve boundary; never strand a peer in MPI.
                    try {
                        std::vector<Tensor> input;
                        for(auto id:op.inputs){if(!registers[id].storage)throw std::runtime_error("missing local register");input.push_back(registers[id]);}
                        execute(input);
                    } catch(const std::exception &error){pending_error=error.what();}
                    catch(...){pending_error="unknown local instruction error";}
                }
            }
            for(auto id:op.inputs)if(size_t(id)>=keep && last_use[id]==int(pc))registers[id]=Tensor();
        }
        checked([&]{compute_context->synchronize();});
        for(size_t i=keep;i<registers.size();++i)registers[i]=Tensor();
        if(normalize_roots) {
            auto weights=populations();auto *data=static_cast<const double*>(weights.data());double total=0;
            for(size_t a=0;a<placement.size();++a)total+=data[a];
            checked([&]{if(!(total>0) || !std::isfinite(total))throw std::runtime_error("invalid global normalization");
                for(size_t a=0;a<placement.size();++a)if(placement[a]==rank)registers[a]=registers[a].scaled(1/std::sqrt(total));});
        }
        environment_valid=cache_environments;++steps;
    } catch(const std::exception &error) {
        pending_error.clear();
        if(transactional)for(size_t i=0;i<nsites;++i)registers[i]=backup[i];else failed=true;
        environment_valid=false;
        for(size_t i=immutable_end;i<registers.size();++i)registers[i]=Tensor();trace.resize(trace_start);
        throw std::runtime_error("MPI host sweep instruction="+std::to_string(pc)+": "+error.what());
    }
}
Tensor MpiHostTtnsEngine::populations() {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    std::vector<double> local(placement.size()),global(placement.size());
    checked([&]{for(size_t a=0;a<placement.size();++a)if(placement[a]==rank){double x=registers[a].norm();local[a]=x*x;}});
    mpi_check(MPI_Allreduce(local.data(),global.data(),int(global.size()),MPI_DOUBLE,MPI_SUM,comm),"MPI populations");
    Tensor out(host_context,{int64_t(global.size())},DType::f64);out.copy_from_host(global.data());return out;
}
std::vector<Tensor> MpiHostTtnsEngine::export_sites() {
    std::lock_guard<std::recursive_mutex> lock(mutex);std::vector<Tensor> out;
    for(size_t i=0;i<nsites;++i){auto value=fetch(i,0);checked([&]{if(rank==0)out.push_back(value.clone());});}return out;
}
std::vector<std::pair<int,Tensor>> MpiHostTtnsEngine::export_owned_sites() const {
    std::lock_guard<std::recursive_mutex> lock(mutex);std::vector<std::pair<int,Tensor>> out;
    for(size_t i=0;i<nsites;++i)if(owners[i]==rank)out.emplace_back(i,registers[i].clone());return out;
}
Tensor MpiHostTtnsEngine::export_owned_site(size_t id) const {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if(id>=nsites || owners[id]!=rank)throw std::invalid_argument("not an owned MPS/TTNS site");
    return registers[id].clone();
}
