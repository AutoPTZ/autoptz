// Each handle belongs to one OutputSender thread. Never touch the UI or disk.
#import <CoreMediaIO/CoreMediaIO.h>
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#include <assert.h>
#include <unistd.h>

typedef struct {
    CMIODeviceID device;
    CMIOStreamID stream;
    CMSimpleQueueRef queue;
    CVPixelBufferPoolRef pool;
    CMVideoFormatDescriptionRef format;
    bool started;
} Output;

static bool readProperty(CMIOObjectID id, UInt32 key, void *out, UInt32 size, UInt32 *used) {
    CMIOObjectPropertyAddress a = {key, kCMIOObjectPropertyScopeGlobal, 0};
    UInt32 n = 0;
    if (CMIOObjectGetPropertyData(id, &a, 0, NULL, size, &n, out)) return false;
    if (used) *used = n;
    return n > 0 && n <= size;
}

static CMIODeviceID lookup(NSString *name) {
    CFStringRef key = (__bridge CFStringRef)name;
    CMIODeviceID device = kCMIODeviceUnknown;
    AudioValueTranslation t = {&key, sizeof(key), &device, sizeof(device)};
    readProperty(kCMIOObjectSystemObject, kCMIOHardwarePropertyDeviceForUID, &t, sizeof(t), NULL);
    return device;
}

static int locate(Output *o, NSString *key, NSString *name) {
    CMIODeviceID manager = lookup(@"13B61FD0-102C-4E91-AE05-D11000000000");
    if (manager == kCMIODeviceUnknown) return -1;
    CMIOObjectPropertyAddress request = {'apcm', kCMIOObjectPropertyScopeGlobal, 0};
    __attribute__((objc_precise_lifetime)) NSString *command = [NSString stringWithFormat:@"%@|%@", key, name];
    CFStringRef value = (__bridge CFStringRef)command;
    if (CMIOObjectSetPropertyData(manager, &request, 0, NULL, sizeof(value), &value))
        return -2;
    // Device list notifications arrive asynchronously. Only this output
    // worker waits. The other cameras and capture threads never join it.
    for (int retry = 0; retry < 25; ++retry) {
        o->device = lookup(key);
        CMIOStreamID streams[8];
        UInt32 length = 0;
        if (o->device != kCMIODeviceUnknown &&
            readProperty(o->device, kCMIODevicePropertyStreams, streams, sizeof(streams), &length)) {
            for (UInt32 j = 0; j < length/sizeof(*streams); ++j) {
                UInt32 direction = 1;
                if (readProperty(streams[j], kCMIOStreamPropertyDirection, &direction,
                                 sizeof(direction), NULL) && direction == 0) {
                    o->stream = streams[j];
                    return 0;
                }
            }
        }
        usleep(20000);
    }
    return -3;
}

void aptz_close(Output *o) {
    if (!o) return;
    @autoreleasepool {
        if (o->started) CMIODeviceStopStream(o->device, o->stream);
        if (o->queue) CFRelease(o->queue);
        if (o->pool) CFRelease(o->pool);
        if (o->format) CFRelease(o->format);
        free(o);
    }
}

static bool setup(Output *o) {
    NSDictionary *attrs = @{(id)kCVPixelBufferWidthKey:@1280, (id)kCVPixelBufferHeightKey:@720,
        (id)kCVPixelBufferPixelFormatTypeKey:@(kCVPixelFormatType_32BGRA),
        (id)kCVPixelBufferIOSurfacePropertiesKey:@{}};
    return CVPixelBufferPoolCreate(NULL, NULL, (__bridge CFDictionaryRef)attrs, &o->pool) == 0
        && CMVideoFormatDescriptionCreate(NULL, kCVPixelFormatType_32BGRA,
                                          1280, 720, NULL, &o->format) == 0;
}

// A NULL callback unregisters the producer. Some CMIO drivers then report
// success but return no queue. Keep this callback alive for the whole process.
static void queueChanged(CMIOStreamID stream, void *token, void *context) {}

Output *aptz_open_source(const char *uid, const char *label, int *status) {
    @autoreleasepool {
        *status = -1;
        if (!uid || !label) return NULL;
        NSString *key = [NSString stringWithUTF8String:uid];
        NSString *name = [NSString stringWithUTF8String:label];
        if (!key || !name) return NULL;
        Output *o = calloc(1, sizeof(Output));
        if (!o) return NULL;
        *status = locate(o, key, name);
        if (*status == 0) {
            *status = -2;
            if (setup(o) && !CMIOStreamCopyBufferQueue(o->stream, queueChanged, NULL, &o->queue)
                && o->queue && !CMIODeviceStartStream(o->device, o->stream)) {
                o->started = true;
                *status = 0;
                return o;
            }
        }
        aptz_close(o);
        return NULL;
    }
}

int aptz_send(Output *o, void *data, size_t stride) {
    @autoreleasepool {
        if (!o || !data || stride < 1280*3) return -1;
        if (CMSimpleQueueGetCount(o->queue)) {
            UInt32 running = 0;
            if (o->started && (!readProperty(o->device, kCMIODevicePropertyDeviceIsAlive,
                               &running, sizeof(running), NULL) || !running)) return -1;
            return 0;
        }
        CVPixelBufferRef pixel = NULL;
        NSDictionary *limit = @{(id)kCVPixelBufferPoolAllocationThresholdKey:@4};
        CVReturn rc = CVPixelBufferPoolCreatePixelBufferWithAuxAttributes(NULL, o->pool,
                                        (__bridge CFDictionaryRef)limit, &pixel);
        if (rc == kCVReturnWouldExceedAllocationThreshold) return 0;
        if (rc) return -1;
        CMSampleBufferRef sample = NULL;
        if (!CVPixelBufferLockBaseAddress(pixel, 0)) {
            vImage_Buffer src = {data,720,1280,stride};
            vImage_Buffer dst = {CVPixelBufferGetBaseAddress(pixel),720,1280,
                                 CVPixelBufferGetBytesPerRow(pixel)};
            vImage_Error err = vImageConvert_BGR888toBGRA8888(&src,NULL,255,&dst,false,kvImageDoNotTile);
            CVPixelBufferUnlockBaseAddress(pixel, 0);
            CMSampleTimingInfo timing = {CMTimeMake(1,30),CMClockGetTime(CMClockGetHostTimeClock()),kCMTimeInvalid};
            if (!err) CMSampleBufferCreateReadyWithImageBuffer(NULL,pixel,o->format,&timing,&sample);
        }
        CFRelease(pixel);
        if (!sample) return -1;
        // CMIO takes the producer's +1 reference on successful enqueue.
        if (CMSimpleQueueEnqueue(o->queue, sample)) { CFRelease(sample); return 0; }
        return 1;
    }
}

#ifdef CHECK_PRODUCER
int main(void) {
    @autoreleasepool {
        Output *slots[8];
        uint8_t *picture = calloc(720,1280*3);
        for (int i=0;i<8;i++) {
            slots[i] = calloc(1,sizeof(Output));
            assert(setup(slots[i]));
            assert(!CMSimpleQueueCreate(NULL,1,&slots[i]->queue));
        }
        for (int tick=0;tick<1800;tick++) {
            for (int i=0;i<8;i++) {
                picture[0] = i; picture[1] = tick; picture[2] = 163;
                assert(aptz_send(slots[i],picture,3840)==1);
                assert(aptz_send(slots[i],picture,3840)==0);
            }
            for (int i=0;i<8;i++) {
                CMSampleBufferRef sample = (CMSampleBufferRef)CMSimpleQueueDequeue(slots[i]->queue);
                CVPixelBufferRef pixel = CMSampleBufferGetImageBuffer(sample);
                CVPixelBufferLockBaseAddress(pixel, kCVPixelBufferLock_ReadOnly);
                uint8_t *p = CVPixelBufferGetBaseAddress(pixel);
                assert(p[0]==i && p[1]==(uint8_t)tick && p[2]==163 && p[3]==255);
                CVPixelBufferUnlockBaseAddress(pixel,kCVPixelBufferLock_ReadOnly);
                CFRelease(sample);
            }
        }
        for (int i=0;i<8;i++) aptz_close(slots[i]);
        free(picture);
        puts("8 isolated queues, 14400 frames checked, 14400 excess frames dropped");
    }
}
#endif
