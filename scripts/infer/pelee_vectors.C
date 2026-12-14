// Turn the counted-array TTrees that uproot writes into the PeLEE NTuple layout: every list branch becomes a
// std::vector<T> branch (what xsec_analyzer and the PeLEE tools bind to), scalars are copied, and uproot's counter
// branches (n<name>) are dropped. Every tree in the input's "nuselection" directory is converted.
//
//   root -l -b -q 'scripts/infer/pelee_vectors.C("out/twin.surrogate.counted.root", "out/twin.surrogate.root")'
//
// Types: Float_t, Double_t, Int_t, UInt_t, Long64_t, ULong64_t, Bool_t, Short_t, UShort_t, Char_t, UChar_t.
#include <TBranch.h>
#include <TDirectory.h>
#include <TFile.h>
#include <TKey.h>
#include <TLeaf.h>
#include <TTree.h>

#include <functional>
#include <iostream>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace pv_impl {

struct Column {
  std::function<void()> fill;   // copies the input buffer into the output buffer for the current entry
  std::shared_ptr<void> keep_in, keep_out;
};

template <typename T>
Column scalar(TTree* in, TTree* out, const std::string& name, const std::string& code) {
  auto buf = std::make_shared<T>();
  in->SetBranchAddress(name.c_str(), buf.get());
  out->Branch(name.c_str(), buf.get(), (name + "/" + code).c_str());
  return {[] {}, buf, nullptr};
}

template <typename T>
Column array(TTree* in, TTree* out, const std::string& name, const std::string& counter, Long64_t max_len) {
  auto n = std::make_shared<Int_t>(0);
  auto buf = std::shared_ptr<T>(new T[max_len > 0 ? max_len : 1], std::default_delete<T[]>());
  auto vec = std::make_shared<std::vector<T>>();
  auto vec_ptr = std::make_shared<std::vector<T>*>(vec.get());
  in->SetBranchAddress(counter.c_str(), n.get());
  in->SetBranchAddress(name.c_str(), buf.get());
  out->Branch(name.c_str(), vec_ptr.get());
  auto keep = std::make_shared<std::pair<std::shared_ptr<Int_t>, std::shared_ptr<T>>>(n, buf);
  return {[n, buf, vec] { vec->assign(buf.get(), buf.get() + *n); }, keep,
          std::make_shared<std::pair<std::shared_ptr<std::vector<T>>, std::shared_ptr<std::vector<T>*>>>(vec, vec_ptr)};
}

template <typename T>
Column make(TTree* in, TTree* out, const std::string& name, const std::string& code, TLeaf* count, Long64_t max_len) {
  if (count) return array<T>(in, out, name, count->GetName(), max_len);
  return scalar<T>(in, out, name, code);
}

void convert_tree(TTree* in, TDirectory* dir) {
  dir->cd();
  TTree* out = new TTree(in->GetName(), in->GetTitle());
  std::set<std::string> counters;
  for (auto* b : *in->GetListOfBranches()) {
    auto* leaf = static_cast<TLeaf*>(static_cast<TBranch*>(b)->GetListOfLeaves()->At(0));
    if (leaf->GetLeafCount()) counters.insert(leaf->GetLeafCount()->GetName());
  }
  std::vector<Column> cols;
  for (auto* b : *in->GetListOfBranches()) {
    std::string name = b->GetName();
    if (counters.count(name)) continue;
    auto* leaf = static_cast<TLeaf*>(static_cast<TBranch*>(b)->GetListOfLeaves()->At(0));
    TLeaf* count = leaf->GetLeafCount();
    Long64_t max_len = count ? static_cast<Long64_t>(in->GetMaximum(count->GetName())) : 0;
    std::string t = leaf->GetTypeName();
    if (t == "Float_t") cols.push_back(make<Float_t>(in, out, name, "F", count, max_len));
    else if (t == "Double_t") cols.push_back(make<Double_t>(in, out, name, "D", count, max_len));
    else if (t == "Int_t") cols.push_back(make<Int_t>(in, out, name, "I", count, max_len));
    else if (t == "UInt_t") cols.push_back(make<UInt_t>(in, out, name, "i", count, max_len));
    else if (t == "Long64_t") cols.push_back(make<Long64_t>(in, out, name, "L", count, max_len));
    else if (t == "ULong64_t") cols.push_back(make<ULong64_t>(in, out, name, "l", count, max_len));
    else if (t == "Bool_t") cols.push_back(make<Bool_t>(in, out, name, "O", count, max_len));
    else if (t == "Short_t") cols.push_back(make<Short_t>(in, out, name, "S", count, max_len));
    else if (t == "UShort_t") cols.push_back(make<UShort_t>(in, out, name, "s", count, max_len));
    else if (t == "Char_t") cols.push_back(make<Char_t>(in, out, name, "B", count, max_len));
    else if (t == "UChar_t") cols.push_back(make<UChar_t>(in, out, name, "b", count, max_len));
    else std::cerr << "pelee_vectors: " << name << " has type " << t << ", skipped\n";
  }
  const Long64_t n = in->GetEntries();
  for (Long64_t i = 0; i < n; ++i) {
    in->GetEntry(i);
    for (auto& c : cols) c.fill();
    out->Fill();
  }
  out->Write();
  std::cout << "pelee_vectors: " << dir->GetName() << "/" << in->GetName() << ": " << n << " entries, " << cols.size()
            << " branches (" << counters.size() << " counters dropped)\n";
  in->ResetBranchAddresses();
  delete out;
}

}  // namespace pv_impl

void pelee_vectors(const char* input, const char* output, const char* directory = "nuselection") {
  std::unique_ptr<TFile> fin(TFile::Open(input, "READ"));
  if (!fin || fin->IsZombie()) { std::cerr << "pelee_vectors: cannot open " << input << "\n"; return; }
  auto* din = fin->GetDirectory(directory);
  if (!din) { std::cerr << "pelee_vectors: no directory " << directory << " in " << input << "\n"; return; }
  std::unique_ptr<TFile> fout(TFile::Open(output, "RECREATE"));
  TDirectory* dout = fout->mkdir(directory);
  std::set<std::string> done;
  for (auto* k : *din->GetListOfKeys()) {
    auto* key = static_cast<TKey*>(k);
    if (std::string(key->GetClassName()) != "TTree" || done.count(key->GetName())) continue;
    done.insert(key->GetName());
    pv_impl::convert_tree(static_cast<TTree*>(key->ReadObj()), dout);
  }
  fout->Close();
}
