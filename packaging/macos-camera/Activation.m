// Main thread only. AutoPTZ.app owns the request. No helper process or second window.
#import <Foundation/Foundation.h>
#import <SystemExtensions/SystemExtensions.h>

static NSString *const extensionID = @"com.autoptz.cameras.extension";
static NSString *status = @"idle";
@interface APTZActivation : NSObject <OSSystemExtensionRequestDelegate>
@property(nonatomic) BOOL removing;
@property(nonatomic, strong) OSSystemExtensionRequest *pending;
@end

@implementation APTZActivation
- (void)requestNeedsUserApproval:(OSSystemExtensionRequest *)request {
    if (request == self.pending) status = @"approval";
}

- (OSSystemExtensionReplacementAction)request:(OSSystemExtensionRequest *)request
    actionForReplacingExtension:(OSSystemExtensionProperties *)existing
    withExtension:(OSSystemExtensionProperties *)proposed {
    return [proposed.bundleVersion compare:existing.bundleVersion options:NSNumericSearch] == NSOrderedAscending
        ? OSSystemExtensionReplacementActionCancel : OSSystemExtensionReplacementActionReplace;
}

- (void)request:(OSSystemExtensionRequest *)request didFailWithError:(NSError *)error {
    if (request != self.pending) return;
    self.pending = nil;
    status = error.localizedDescription;
}

- (void)request:(OSSystemExtensionRequest *)request didFinishWithResult:(OSSystemExtensionRequestResult)result {
    if (request != self.pending) return;
    self.pending = nil;
    BOOL reboot = result == OSSystemExtensionRequestWillCompleteAfterReboot;
    if (self.removing) status = reboot ? @"removal-restart" : @"removed";
    else status = reboot ? @"restart" : @"ready";
}

- (void)request:(OSSystemExtensionRequest *)request foundProperties:(NSArray<OSSystemExtensionProperties *> *)properties {
    if (request != self.pending) return;
    self.pending = nil;
    status = @"missing";
    for (OSSystemExtensionProperties *item in properties) {
        if (item.isAwaitingUserApproval) status = @"approval";
        if (item.isEnabled && !item.isUninstalling) {
            NSString *path = [NSBundle.mainBundle.bundlePath stringByAppendingPathComponent:
                @"Contents/Library/SystemExtensions/com.autoptz.cameras.extension.systemextension"];
            NSString *version = [[NSBundle bundleWithPath:path] objectForInfoDictionaryKey:@"CFBundleVersion"];
            status = version && [version compare:item.bundleVersion options:NSNumericSearch] == NSOrderedDescending
                ? @"update" : @"ready";
            break;
        }
    }
}
@end

// mode 0 reads state, 1 checks installation, 2 activates, 3 deactivates.
const char *aptz_webcam_setup(int mode) {
    static APTZActivation *delegate;
    if (!NSThread.isMainThread) return "Use the main thread";
    if (!delegate) delegate = [APTZActivation new];
    if (mode && !delegate.pending) {
        if (![NSBundle.mainBundle.bundlePath hasPrefix:@"/Applications/"]) return "Move AutoPTZ to Applications and reopen it.";
        dispatch_queue_t queue = dispatch_get_main_queue();
        delegate.removing = mode == 3;
        if (delegate.removing)
            delegate.pending = [OSSystemExtensionRequest deactivationRequestForExtension:extensionID queue:queue];
        else if (mode == 2)
            delegate.pending = [OSSystemExtensionRequest activationRequestForExtension:extensionID queue:queue];
        else
            delegate.pending = [OSSystemExtensionRequest propertiesRequestForExtension:extensionID queue:queue];
        delegate.pending.delegate = delegate;
        status = @"working";
        [OSSystemExtensionManager.sharedManager submitRequest:delegate.pending];
    }
    return status.UTF8String;
}
