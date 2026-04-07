#include <iostream>
#include <vector>
#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_ir_build.h"
#include "all_ops.h"

using namespace std;
using namespace ge;
using ge::Operator;

bool GenGraph(Graph& graph) {
    auto shape_data = vector<int64_t>({4, 4});
    TensorDesc desc_data(ge::Shape(shape_data), FORMAT_ND, DT_FLOAT);

    auto data = op::Data("data");
    data.update_input_desc_x(desc_data);
    data.update_output_desc_y(desc_data);

    Operator custom_add("custom_add", "PortableAddCustomOp");
    custom_add.SetInput("x1", data);
    custom_add.SetInput("x2", data);
    custom_add.UpdateOutputDesc("y", desc_data);

    std::vector<Operator> inputs{data};
    std::vector<Operator> outputs{custom_add};

    graph.SetInputs(inputs).SetOutputs(outputs);
    graph.SaveToFile("./single_add.air");

    return true;
}

int main(int argc, char* argv[]) {
    cout << "========== Test Start ==========" << endl;
    Graph graph1("IrGraph1");
    bool ret = GenGraph(graph1);

    if (!ret) {
        cout << "========== Generate Graph1 Failed! ==========" << endl;
        return -1;
    } else {
        cout << "========== Generate Graph1 Success! ==========" << endl;
    }
    return 0;
}
