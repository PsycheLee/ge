#include <iostream>
#include <vector>
#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "operator_reg.h"
#include "all_ops.h"

using namespace std;
using namespace ge;
using ge::Operator;

namespace ge {
REG_OP(Add)
    .INPUT(x1, TensorType({DT_FLOAT, DT_INT32, DT_INT64, DT_FLOAT16, DT_INT16, DT_INT8, DT_UINT8, DT_DOUBLE,
                           DT_COMPLEX128, DT_COMPLEX64, DT_STRING}))
    .INPUT(x2, TensorType({DT_FLOAT, DT_INT32, DT_INT64, DT_FLOAT16, DT_INT16, DT_INT8, DT_UINT8, DT_DOUBLE,
                           DT_COMPLEX128, DT_COMPLEX64, DT_STRING}))
    .OUTPUT(y, TensorType({DT_FLOAT, DT_INT32, DT_INT64, DT_FLOAT16, DT_INT16, DT_INT8, DT_UINT8, DT_DOUBLE,
                           DT_COMPLEX128, DT_COMPLEX64, DT_STRING}))
    .OP_END_FACTORY_REG(Add);
}

bool GenGraph(Graph& graph) {
    auto shape_data = vector<int64_t>({4, 4});
    TensorDesc desc_data(ge::Shape(shape_data), FORMAT_ND, DT_FLOAT);

    auto data = op::Data("data");
    data.update_input_desc_x(desc_data);
    data.update_output_desc_y(desc_data);

    auto add1 = op::Add("add1")
        .set_input_x1(data)
        .set_input_x2(data);

    std::vector<Operator> inputs{data};
    std::vector<Operator> outputs{add1};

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
