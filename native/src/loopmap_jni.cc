// JNI bridge for loopmap.engine.LoopMapNative; calls only the C functions of loopmap_api.h.
#include <jni.h>

#include <string>

#include "loopmap_api.h"

namespace {
struct Ctx { JNIEnv* env; jobject listener; jmethodID method; loopmap_job* job; };
void on_progress(const char* stage, double fraction, void* user) {
  auto* c = static_cast<Ctx*>(user);
  if (!c->method) return;
  jstring s = c->env->NewStringUTF(stage);
  c->env->CallVoidMethod(c->listener, c->method, s, fraction);
  if (c->env->ExceptionCheck()) {  // a throwing listener cancels the job
    c->env->ExceptionClear();
    loopmap_cancel(c->job);
    c->method = nullptr;
  }
  if (s) c->env->DeleteLocalRef(s);
}
// Real UTF-8 both ways: JNI's own "modified UTF-8" breaks paths with emoji.
std::string text(JNIEnv* env, jstring s) {
  if (!s) return {};
  jclass c = env->FindClass("java/lang/String");
  auto b = (jbyteArray)env->CallObjectMethod(s, env->GetMethodID(c, "getBytes", "(Ljava/lang/String;)[B"), env->NewStringUTF("UTF-8"));
  if (env->ExceptionCheck() || !b) { env->ExceptionClear(); return {}; }
  std::string r(env->GetArrayLength(b), 0);
  env->GetByteArrayRegion(b, 0, (jsize)r.size(), reinterpret_cast<jbyte*>(&r[0]));
  return r;
}
jstring text(JNIEnv* env, const char* s) {
  const std::string v = s;
  jbyteArray b = env->NewByteArray((jsize)v.size());
  if (!b) return nullptr;
  env->SetByteArrayRegion(b, 0, (jsize)v.size(), reinterpret_cast<const jbyte*>(v.data()));
  jclass c = env->FindClass("java/lang/String");
  return (jstring)env->NewObject(c, env->GetMethodID(c, "<init>", "([BLjava/lang/String;)V"), b, env->NewStringUTF("UTF-8"));
}
loopmap_job* J(jlong h) { return reinterpret_cast<loopmap_job*>(static_cast<intptr_t>(h)); }
}  // namespace

extern "C" {
JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM*, void*) { return JNI_VERSION_1_6; }
JNIEXPORT jstring JNICALL Java_loopmap_engine_LoopMapNative_version(JNIEnv* env, jclass) { return text(env, loopmap_version()); }
JNIEXPORT jlong JNICALL Java_loopmap_engine_LoopMapNative_create(JNIEnv*, jclass) { return (jlong) reinterpret_cast<intptr_t>(loopmap_create()); }
JNIEXPORT jint JNICALL Java_loopmap_engine_LoopMapNative_run(JNIEnv* env, jclass, jlong h, jstring options, jobject listener) {
  try {
    Ctx c{env, listener, nullptr, J(h)};
    if (listener) {
      c.method = env->GetMethodID(env->GetObjectClass(listener), "onProgress", "(Ljava/lang/String;D)V");
      if (env->ExceptionCheck()) env->ExceptionClear();
    }
    return loopmap_run(J(h), text(env, options).c_str(), on_progress, &c);
  } catch (...) { return LOOPMAP_FAILED; }
}
JNIEXPORT void JNICALL Java_loopmap_engine_LoopMapNative_cancel(JNIEnv*, jclass, jlong h) { loopmap_cancel(J(h)); }
JNIEXPORT jstring JNICALL Java_loopmap_engine_LoopMapNative_lastError(JNIEnv* env, jclass, jlong h) { return text(env, loopmap_error(J(h))); }
JNIEXPORT jstring JNICALL Java_loopmap_engine_LoopMapNative_report(JNIEnv* env, jclass, jlong h) { return text(env, loopmap_report_json(J(h))); }
JNIEXPORT void JNICALL Java_loopmap_engine_LoopMapNative_destroy(JNIEnv*, jclass, jlong h) { loopmap_destroy(J(h)); }
}
