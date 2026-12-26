// A CUPTI user range wraps one invocation of the resident matrix product.
// A single metrics pass is required. Never use instrumented times as timings.
#include <cupti_target.h>
#include <cupti_range_profiler.h>
#include <cupti_profiler_host.h>
#include <cupti_version.h>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstring>

using Bytes = std::vector<uint8_t>;
static CUpti_Profiler_Host_Object *host;
static CUpti_RangeProfiler_Object *range;
static Bytes config, availability, data;
static const char* metrics[]={"dram__bytes_read.sum","dram__bytes_write.sum","lts__t_bytes.sum"};
static const size_t nMetrics=sizeof(metrics)/sizeof(*metrics);
static std::string error;
static void check(CUptiResult code,const char* where){
    if(code==CUPTI_SUCCESS) return;
    const char* msg=nullptr;
    cuptiGetResultString(code,&msg);
    throw std::runtime_error(std::string(where)+": "+(msg?msg:std::to_string(code)));
}
#define DO(name,arg) check(name(&arg),#name)
#define PARAM(name,var) CUpti_##name##_Params var={CUpti_##name##_Params_STRUCT_SIZE}
#define CATCH catch (const std::exception& e) { error=e.what(); return error.c_str(); } return nullptr;

extern "C" const char* prepare(void *ctx, uint32_t *version){
    try {
        check(cuptiGetVersion(version),"cuptiGetVersion");
        PARAM(Profiler_Initialize,init);
        DO(cuptiProfilerInitialize,init);
        PARAM(Device_GetChipName,chip);
        chip.deviceIndex=0;
        DO(cuptiDeviceGetChipName,chip);
        PARAM(Profiler_GetCounterAvailability,avail);
        avail.ctx=(CUcontext)ctx;
        DO(cuptiProfilerGetCounterAvailability,avail);
        availability.resize(avail.counterAvailabilityImageSize);
        avail.pCounterAvailabilityImage=availability.data();
        DO(cuptiProfilerGetCounterAvailability,avail);
        PARAM(Profiler_Host_Initialize,h);
        h.profilerType=CUPTI_PROFILER_TYPE_RANGE_PROFILER;
        h.pChipName=chip.pChipName;
        h.pCounterAvailabilityImage=availability.data();
        DO(cuptiProfilerHostInitialize,h);
        host=h.pHostObject;
        PARAM(Profiler_Host_ConfigAddMetrics,add);
        add.pHostObject=host;
        add.ppMetricNames=metrics;
        add.numMetrics=nMetrics;
        DO(cuptiProfilerHostConfigAddMetrics,add);
        PARAM(Profiler_Host_GetConfigImageSize,s);
        s.pHostObject=host;
        DO(cuptiProfilerHostGetConfigImageSize,s);
        config.resize(s.configImageSize);
        PARAM(Profiler_Host_GetConfigImage,g);
        g.pHostObject=host;
        g.pConfigImage=config.data();
        g.configImageSize=config.size();
        DO(cuptiProfilerHostGetConfigImage,g);
        PARAM(Profiler_Host_GetNumOfPasses,passes);
        passes.pConfigImage=config.data();
        passes.configImageSize=config.size();
        DO(cuptiProfilerHostGetNumOfPasses,passes);
        if(passes.numOfPasses!=1)throw std::runtime_error("Need one metrics pass");
    } CATCH
}

extern "C" const char* begin_sample(void* ctx){
    try {
        PARAM(RangeProfiler_Enable,en);
        en.ctx=(CUcontext)ctx;
        DO(cuptiRangeProfilerEnable,en);
        range=en.pRangeProfilerObject;
        PARAM(RangeProfiler_GetCounterDataSize,sz);
        sz.pRangeProfilerObject=range;
        sz.pMetricNames=metrics;
        sz.numMetrics=nMetrics;
        sz.maxNumOfRanges=1;
        sz.maxNumRangeTreeNodes=2;
        DO(cuptiRangeProfilerGetCounterDataSize,sz);
        data.assign(sz.counterDataSize,0);
        PARAM(RangeProfiler_CounterDataImage_Initialize,i);
        i.pRangeProfilerObject=range;
        i.counterDataSize=data.size();
        i.pCounterData=data.data();
        DO(cuptiRangeProfilerCounterDataImageInitialize,i);
        PARAM(RangeProfiler_SetConfig,c);
        c.pRangeProfilerObject=range;
        c.configSize=config.size();
        c.pConfig=config.data();
        c.counterDataImageSize=data.size();
        c.pCounterDataImage=data.data();
        c.range=CUPTI_UserRange;
        c.replayMode=CUPTI_UserReplay;
        c.maxRangesPerPass=c.numNestingLevels=c.minNestingLevel=c.targetNestingLevel=1;
        DO(cuptiRangeProfilerSetConfig,c);
        PARAM(RangeProfiler_Start,s);
        s.pRangeProfilerObject=range;
        DO(cuptiRangeProfilerStart,s);
        PARAM(RangeProfiler_PushRange,r);
        r.pRangeProfilerObject=range;
        r.pRangeName="product";
        DO(cuptiRangeProfilerPushRange,r);
    } CATCH
}

extern "C" const char* end_sample(double* output){
    try {
        PARAM(RangeProfiler_PopRange,p);
        p.pRangeProfilerObject=range;
        DO(cuptiRangeProfilerPopRange,p);
        PARAM(RangeProfiler_Stop,s);
        s.pRangeProfilerObject=range;
        DO(cuptiRangeProfilerStop,s);
        PARAM(RangeProfiler_DecodeData,d);
        d.pRangeProfilerObject=range;
        DO(cuptiRangeProfilerDecodeData,d);
        PARAM(RangeProfiler_Disable,off);
        off.pRangeProfilerObject=range;
        DO(cuptiRangeProfilerDisable,off);
        PARAM(RangeProfiler_GetCounterDataInfo,k);
        k.pCounterDataImage=data.data();
        k.counterDataImageSize=data.size();
        DO(cuptiRangeProfilerGetCounterDataInfo,k);
        if(!s.isAllPassSubmitted || d.numOfRangeDropped || k.numTotalRanges!=1)
            throw std::runtime_error("Incomplete metrics pass or dropped range");
        PARAM(Profiler_Host_EvaluateToGpuValues,e);
        e.pHostObject=host;
        e.pCounterDataImage=data.data();
        e.counterDataImageSize=data.size();
        e.ppMetricNames=metrics;
        e.numMetrics=nMetrics;
        e.pMetricValues=output;
        DO(cuptiProfilerHostEvaluateToGpuValues,e);
    } CATCH
}

extern "C" const char* finish(){
    try {
        PARAM(Profiler_Host_Deinitialize,h);
        h.pHostObject=host;
        DO(cuptiProfilerHostDeinitialize,h);
        PARAM(Profiler_DeInitialize,i);
        DO(cuptiProfilerDeInitialize,i);
    } CATCH
}
