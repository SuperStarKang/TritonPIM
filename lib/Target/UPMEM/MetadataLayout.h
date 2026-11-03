#ifndef TRITON_SHARED_TARGET_UPMEM_METADATA_LAYOUT_H_
#define TRITON_SHARED_TARGET_UPMEM_METADATA_LAYOUT_H_

#include "CEmitter.h"
#include "triton-shared/Dialect/PIMTarget/UPMEM/IR/UPMEMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace upmem_codegen {

// One wire ABI for both the host C++ and DPU C translations. In particular,
// index travels as int32_t, as it did in the individual scalar transfers.
// Explicit padding and packed/aligned declarations avoid depending on either
// compiler's native struct layout. Every field still has natural alignment.
//
// A model kernel (--upmem-to-model-host, --upmem-to-model-device) starts its metadata with a
// 16-byte header: the kernel kind, which picks its body in the phase program, and the MRAM
// offsets of its three bindings, which the body reads instead of linked symbols. DPU code
// holds MRAM pointers as offsets: the linker rewrites a reference to an MRAM symbol at
// 0x08000000 + o (dpu.lds) to o.
struct MetadataLayout {
  static constexpr int64_t kHeaderBytes = 16;
  struct Field {
    StringRef symbol;
    Type type;
    std::string name;
    std::string ctype;
    int64_t offset;
    int64_t bytes;
  };
  SmallVector<Field> fields;
  std::string symbol = "_pim_metadata";
  int64_t bytes = 0;
  bool header = false;

  LogicalResult init(ModuleOp module, bool withHeader = false) {
    header = withHeader;
    bytes = header ? kHeaderBytes : 0;
    unsigned suffix = 0;
    while (SymbolTable::lookupSymbolIn(module, symbol))
      symbol = "_pim_metadata_" + std::to_string(++suffix);
    for (auto var : module.getOps<upmem::HostVarOp>()) {
      Type type = var.getType();
      std::string ct = CEmitter::scalarType(type, /*hostSide=*/false);
      if (ct.empty())
        return var.emitError("unsupported metadata field type");
      int64_t size = type.isIndex() ? 4 : (type.getIntOrFloatBitWidth() + 7) / 8;
      bytes = (bytes + size - 1) / size * size;
      fields.push_back({var.getSymName(), type,
                        "f" + std::to_string(fields.size()), ct, bytes, size});
      bytes += size;
    }
    bytes = (bytes + 7) / 8 * 8;
    return success();
  }

  const Field *find(StringRef name) const {
    for (const Field &field : fields)
      if (field.symbol == name)
        return &field;
    return nullptr;
  }

  // body: the struct of one body in a phase program, named through the program's PIM_BODY macro.
  void emit(raw_ostream &os, bool body = false) const {
    if (fields.empty() && !header)
      return;
    std::string name = body ? "PIM_BODY(metadata)" : "_pim_metadata_t";
    auto check = [&](const std::string &suffix) {
      return body ? "PIM_BODY(metadata_" + suffix + ")" : "_pim_metadata_" + suffix;
    };
    os << "#include <stddef.h>\n"
       << "struct __attribute__((packed, aligned(8))) " << name << " {\n";
    int64_t cursor = 0;
    if (header) {
      os << "  uint32_t pim_kind;\n  uint32_t pim_address[3];\n";
      cursor = kHeaderBytes;
    }
    unsigned padding = 0;
    auto padTo = [&](int64_t end) {
      if (end != cursor)
        os << "  uint8_t _pad" << padding++ << "[" << end - cursor << "];\n";
      cursor = end;
    };
    for (const Field &field : fields) {
      padTo(field.offset);
      os << "  " << field.ctype << " " << field.name << "; // "
         << field.symbol << "\n";
      cursor += field.bytes;
    }
    padTo(bytes);
    os << "};\n";
    // These assertions work in both C and C++ and are checked when users build
    // the generated sources, including with different host/DPU compilers.
    // The UPMEM stddef.h offsetof macro casts a pointer to size_t, which is not
    // an integer constant expression in C. Use the GCC/Clang builtin directly.
    os << "typedef char " << check("size_check") << "["
       << "sizeof(struct " << name << ") == " << bytes << " ? 1 : -1];\n";
    for (const Field &field : fields)
      os << "typedef char " << check(field.name + "_check") << "["
         << "__builtin_offsetof(struct " << name << ", " << field.name << ") == "
         << field.offset << " && sizeof(((struct " << name << "*)0)->"
         << field.name << ") == " << field.bytes << " ? 1 : -1];\n";
    os << "\n";
  }
};

} // namespace upmem_codegen
} // namespace mlir

#endif
