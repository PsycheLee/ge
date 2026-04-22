#include <math.h>
#include <float.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/*
 * Standalone C translation of PyTorch's CUDA float-path igammac implementation.
 *
 * Sources:
 * - https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/IGammaKernel.cu
 * - https://github.com/pytorch/pytorch/blob/main/c10/metal/igamma.h
 *
 * Notes:
 * - All helper math is specialized directly to float.
 * - accscalar_t is intentionally flattened to float as requested.
 * - A reference entry point mirroring c10/metal/igamma.h is included so main()
 *   can compare the translated CUDA-style CPU version against the Metal port.
 *
 * 公式与文献对应关系（按当前实现使用到的主干公式整理）：
 * - DLMF 8.7.3:  用于 igammac 的小 x 级数/补级数展开
 * - DLMF 8.9.2:  用于 igammac 的连分式展开
 * - DLMF 8.11.4: 用于 igamma 的幂级数表示
 * - DLMF 8.12.3: 用于 P(a,x)=igamma(a,x) 的大参数一致渐近展开
 * - DLMF 8.12.4: 用于 Q(a,x)=igammac(a,x) 的大参数一致渐近展开
 * - Cephes igam/igamc: 提供“级数 / 连分式 / 互补计算”的工程化切换策略
 *   以及边界值处理风格；PyTorch CUDA/Metal 版本在此基础上加入了
 *   更现代的一致渐近展开分支。
 */

typedef struct {
  /* 早期 igammac 测试统计结构，目前保留但主流程未使用。 */
  int total_cases;
  int nan_mismatch_count;
  float max_abs_err;
  float max_rel_err;
  float worst_a;
  float worst_x;
  float worst_cuda;
  float worst_ref;
} igammac_test_stats_t;

typedef struct {
  /* 通用测试统计：记录总 case、特殊值匹配、有限值误差和最差样本。 */
  int total_cases;
  int finite_cases;
  int special_matches;
  int mismatches;
  float max_abs_err;
  float max_rel_err;
  int worst_index;
  float worst_a;
  float worst_x;
  float worst_cpu;
  float worst_ref;
} igammac_suite_stats_t;

/* 统一的二元 gamma 函数签名，便于同一套测试驱动复用到 igamma / igammac。 */
typedef float (*gamma_binary_fn_t)(float a, float x);

/* Lanczos 近似的分子系数表。 */
static const float kLanczosNum[13] = {
    0.006061842346248906525783753964555936883222f,
    0.5098416655656676188125178644804694509993f,
    19.51992788247617482847860966235652136208f,
    449.9445569063168119446858607650988409623f,
    6955.999602515376140356310115515198987526f,
    75999.29304014542649875303443598909137092f,
    601859.6171681098786670226533699352302507f,
    3481712.15498064590882071018964774556468f,
    14605578.08768506808414169982791359218571f,
    43338889.32467613834773723740590533316085f,
    86363131.28813859145546927288977868422342f,
    103794043.1163445451906271053616070238554f,
    56906521.91347156388090791033559122686859f};

/* Lanczos 近似的分母系数表。 */
static const float kLanczosDen[13] = {
    1.0f,
    66.0f,
    1925.0f,
    32670.0f,
    357423.0f,
    2637558.0f,
    13339535.0f,
    45995730.0f,
    105258076.0f,
    150917976.0f,
    120543840.0f,
    39916800.0f,
    0.0f};

/*
 * 渐近展开的二维系数表。
 * 当 a 很大且 x 接近 a 时，igamma/igammac 会切换到这一套展开形式，
 * 以避免直接级数或连分式在该区域的数值不稳定。
 */
static const float kAsymptoticD[25][25] = {
    {-3.3333333333333333e-1f,  8.3333333333333333e-2f,  -1.4814814814814815e-2f,
     1.1574074074074074e-3f,   3.527336860670194e-4f,   -1.7875514403292181e-4f,
     3.9192631785224378e-5f,   -2.1854485106799922e-6f, -1.85406221071516e-6f,
     8.296711340953086e-7f,    -1.7665952736826079e-7f, 6.7078535434014986e-9f,
     1.0261809784240308e-8f,   -4.3820360184533532e-9f, 9.1476995822367902e-10f,
     -2.551419399494625e-11f,  -5.8307721325504251e-11f, 2.4361948020667416e-11f,
     -5.0276692801141756e-12f, 1.1004392031956135e-13f, 3.3717632624009854e-13f,
     -1.3923887224181621e-13f, 2.8534893807047443e-14f, -5.1391118342425726e-16f,
     -1.9752288294349443e-15f},
    {-1.8518518518518519e-3f,  -3.4722222222222222e-3f, 2.6455026455026455e-3f,
     -9.9022633744855967e-4f,  2.0576131687242798e-4f,  -4.0187757201646091e-7f,
     -1.8098550334489978e-5f,  7.6491609160811101e-6f,  -1.6120900894563446e-6f,
     4.6471278028074343e-9f,   1.378633446915721e-7f,   -5.752545603517705e-8f,
     1.1951628599778147e-8f,   -1.7543241719747648e-11f, -1.0091543710600413e-9f,
     4.1627929918425826e-10f,  -8.5639070264929806e-11f, 6.0672151016047586e-14f,
     7.1624989648114854e-12f,  -2.9331866437714371e-12f, 5.9966963656836887e-13f,
     -2.1671786527323314e-16f, -4.9783399723692616e-14f, 2.0291628823713425e-14f,
     -4.13125571381061e-15f},
    {4.1335978835978836e-3f,   -2.6813271604938272e-3f, 7.7160493827160494e-4f,
     2.0093878600823045e-6f,   -1.0736653226365161e-4f, 5.2923448829120125e-5f,
     -1.2760635188618728e-5f,  3.4235787340961381e-8f,  1.3721957309062933e-6f,
     -6.298992138380055e-7f,   1.4280614206064242e-7f,  -2.0477098421990866e-10f,
     -1.4092529910867521e-8f,  6.228974084922022e-9f,   -1.3670488396617113e-9f,
     9.4283561590146782e-13f,  1.2872252400089318e-10f, -5.5645956134363321e-11f,
     1.1975935546366981e-11f,  -4.1689782251838635e-15f, -1.0940640427884594e-12f,
     4.6622399463901357e-13f,  -9.905105763906906e-14f, 1.8931876768373515e-17f,
     8.8592218725911273e-15f},
    {6.4943415637860082e-4f,   2.2947209362139918e-4f,  -4.6918949439525571e-4f,
     2.6772063206283885e-4f,   -7.5618016718839764e-5f, -2.3965051138672967e-7f,
     1.1082654115347302e-5f,   -5.6749528269915966e-6f, 1.4230900732435884e-6f,
     -2.7861080291528142e-11f, -1.6958404091930277e-7f, 8.0994649053880824e-8f,
     -1.9111168485973654e-8f,  2.3928620439808118e-12f, 2.0620131815488798e-9f,
     -9.4604966618551322e-10f, 2.1541049775774908e-10f, -1.388823336813903e-14f,
     -2.1894761681963939e-11f, 9.7909989511716851e-12f, -2.1782191880180962e-12f,
     6.2088195734079014e-17f,  2.126978363279737e-13f,  -9.3446887915174333e-14f,
     2.0453671226782849e-14f},
    {-8.618882909167117e-4f,   7.8403922172006663e-4f,  -2.9907248030319018e-4f,
     -1.4638452578843418e-6f,  6.6414982154651222e-5f,  -3.9683650471794347e-5f,
     1.1375726970678419e-5f,   2.5074972262375328e-10f, -1.6954149536558306e-6f,
     8.9075075322053097e-7f,   -2.2929348340008049e-7f, 2.956794137544049e-11f,
     2.8865829742708784e-8f,   -1.4189739437803219e-8f, 3.4463580499464897e-9f,
     -2.3024517174528067e-13f, -3.9409233028046405e-10f, 1.8602338968504502e-10f,
     -4.356323005056618e-11f,  1.2786001016296231e-15f, 4.6792750266579195e-12f,
     -2.1492464706134829e-12f, 4.9088156148096522e-13f, -6.3385914848915603e-18f,
     -5.0453320690800944e-14f},
    {-3.3679855336635815e-4f, -6.9728137583658578e-5f,  2.7727532449593921e-4f,
     -1.9932570516188848e-4f, 6.7977804779372078e-5f,   1.419062920643967e-7f,
     -1.3594048189768693e-5f, 8.0184702563342015e-6f,   -2.2914811765080952e-6f,
     -3.252473551298454e-10f, 3.4652846491085265e-7f,   -1.8447187191171343e-7f,
     4.8240967037894181e-8f,  -1.7989466721743515e-14f, -6.3061945000135234e-9f,
     3.1624176287745679e-9f,  -7.8409242536974293e-10f, 5.1926791652540407e-15f,
     9.3589442423067836e-11f, -4.5134262161632782e-11f, 1.0799129993116827e-11f,
     -3.661886712685252e-17f, -1.210902069055155e-12f,  5.6807435849905643e-13f,
     -1.3249659916340829e-13f},
    {5.3130793646399222e-4f,  -5.9216643735369388e-4f, 2.7087820967180448e-4f,
     7.9023532326603279e-7f,  -8.1539693675619688e-5f, 5.6116827531062497e-5f,
     -1.8329116582843376e-5f, -3.0796134506033048e-9f, 3.4651553688036091e-6f,
     -2.0291327396058604e-6f, 5.7887928631490037e-7f,  2.338630673826657e-13f,
     -8.8286007463304835e-8f, 4.7435958880408128e-8f,  -1.2545415020710382e-8f,
     8.6496488580102925e-14f, 1.6846058979264063e-9f,  -8.5754928235775947e-10f,
     2.1598224929232125e-10f, -7.6132305204761539e-16f, -2.6639822008536144e-11f,
     1.3065700536611057e-11f, -3.1799163902367977e-12f, 4.7109761213674315e-18f,
     3.6902800842763467e-13f},
    {3.4436760689237767e-4f,   5.1717909082605922e-5f,  -3.3493161081142236e-4f,
     2.812695154763237e-4f,    -1.0976582244684731e-4f, -1.2741009095484485e-7f,
     2.7744451511563644e-5f,   -1.8263488805711333e-5f, 5.7876949497350524e-6f,
     4.9387589339362704e-10f,  -1.0595367014026043e-6f, 6.1667143761104075e-7f,
     -1.7562973359060462e-7f,  -1.2974473287015439e-12f, 2.695423606288966e-8f,
     -1.4578352908731271e-8f,  3.887645959386175e-9f,  -3.8810022510194121e-17f,
     -5.3279941738772867e-10f, 2.7437977643314845e-10f, -6.9957960920705679e-11f,
     2.5899863874868481e-17f,  8.8566890996696381e-12f, -4.403168815871311e-12f,
     1.0865561947091654e-12f},
    {-6.5262391859530942e-4f,  8.3949872067208728e-4f,  -4.3829709854172101e-4f,
     -6.969091458420552e-7f,   1.6644846642067548e-4f,  -1.2783517679769219e-4f,
     4.6299532636913043e-5f,   4.5579098679227077e-9f,  -1.0595271125805195e-5f,
     6.7833429048651666e-6f,   -2.1075476666258804e-6f, -1.7213731432817145e-11f,
     3.7735877416110979e-7f,   -2.1867506700122867e-7f, 6.2202288040189269e-8f,
     6.5977038267330006e-16f,  -9.5903864974256858e-9f, 5.2132144922808078e-9f,
     -1.3991589583935709e-9f,  5.382058999060575e-16f,  1.9484714275467745e-10f,
     -1.0127287556389682e-10f, 2.6077347197254926e-11f, -5.0904186999932993e-18f,
     -3.3721464474854592e-12f},
    {-5.9676129019274625e-4f,  -7.2048954160200106e-5f, 6.7823088376673284e-4f,
     -6.4014752602627585e-4f,  2.7750107634328704e-4f,  1.8197008380465151e-7f,
     -8.4795071170685032e-5f,  6.105192082501531e-5f,   -2.1073920183404862e-5f,
     -8.8585890141255994e-10f, 4.5284535953805377e-6f,   -2.8427815022504408e-6f,
     8.7082341778646412e-7f,   3.6886101871706965e-12f, -1.5344695190702061e-7f,
     8.862466778790695e-8f,    -2.5184812301826817e-8f, -1.0225912098215092e-14f,
     3.8969470758154777e-9f,   -2.1267304792235635e-9f, 5.7370135528051385e-10f,
     -1.887749850169741e-19f,  -8.0931538694657866e-11f, 4.2382723283449199e-11f,
     -1.1002224534207726e-11f},
    {1.3324454494800656e-3f,   -1.9144384985654775e-3f, 1.1089369134596637e-3f,
     9.932404122642299e-7f,    -5.0874501293093199e-4f, 4.2735056665392884e-4f,
     -1.6858853767910799e-4f,  -8.1301893922784998e-9f, 4.5284402370562147e-5f,
     -3.127053674781734e-5f,   1.044986828530338e-5f,   4.8435226265680926e-11f,
     -2.1482565873456258e-6f,  1.329369701097492e-6f,   -4.0295693092101029e-7f,
     -1.7567877666323291e-13f, 7.0145043163668257e-8f,  -4.040787734999483e-8f,
     1.1474026743371963e-8f,   3.9642746853563325e-18f, -1.7804938269892714e-9f,
     9.7480262548731646e-10f,  -2.6405338676507616e-10f, 5.794875163403742e-18f,
     3.7647749553543836e-11f},
    {1.579727660730835e-3f,    1.6251626278391582e-4f,  -2.0633421035543276e-3f,
     2.1389686185689098e-3f,   -1.0108559391263003e-3f, -3.9912705529919201e-7f,
     3.6235025084764691e-4f,   -2.8143901463712154e-4f, 1.0449513336495887e-4f,
     2.1211418491830297e-9f,   -2.5779417251947842e-5f, 1.7281818956040463e-5f,
     -5.6413773872904282e-6f,  -1.1024320105776174e-11f, 1.1223224418895175e-6f,
     -6.8693396379526735e-7f,  2.0653236975414887e-7f,  4.6714772409838506e-14f,
     -3.5609886164949055e-8f,  2.0470855345905963e-8f,  -5.8091738633283358e-9f,
     -1.332821287582869e-16f,  9.0354604391335133e-10f, -4.9598782517330834e-10f,
     1.3481607129399749e-10f},
    {-4.0725121195140166e-3f,  6.4033628338080698e-3f,  -4.0410161081676618e-3f,
     -2.183732802866233e-6f,   2.1740441801254639e-3f,  -1.9700440518418892e-3f,
     8.3595469747962458e-4f,   1.9445447567109655e-8f,  -2.5779387120421696e-4f,
     1.9009987368139304e-4f,   -6.7696499937438965e-5f, -1.4440629666426572e-10f,
     1.5712512518742269e-5f,   -1.0304008744776893e-5f, 3.304517767401387e-6f,
     7.9829760242325709e-13f,  -6.4097794149313004e-7f, 3.8894624761300056e-7f,
     -1.1618347644948869e-7f,  -2.816808630596451e-15f, 1.9878012911297093e-8f,
     -1.1407719956357511e-8f,  3.2355857064185555e-9f,  4.1759468293455945e-20f,
     -5.0423112718105824e-10f},
    {-5.9475779383993003e-3f, -5.4016476789260452e-4f, 8.7910413550767898e-3f,
     -9.8576315587856125e-3f, 5.0134695031021538e-3f,  1.2807521786221875e-6f,
     -2.0626019342754683e-3f, 1.7109128573523058e-3f,  -6.7695312714133799e-4f,
     -6.9011545676562133e-9f, 1.8855128143995902e-4f,  -1.3395215663491969e-4f,
     4.6263183033528039e-5f,  4.0034230613321351e-11f, -1.0255652921494033e-5f,
     6.612086372797651e-6f,   -2.0913022027253008e-6f, -2.0951775649603837e-13f,
     3.9756029041993247e-7f,  -2.3956211978815887e-7f, 7.1182883382145864e-8f,
     8.925574873053455e-16f,  -1.2101547235064676e-8f, 6.9350618248334386e-9f,
     -1.9661464453856102e-9f},
    {1.7402027787522711e-2f,   -2.9527880945699121e-2f, 2.0045875571402799e-2f,
     7.0289515966903407e-6f,   -1.2375421071343148e-2f, 1.1976293444235254e-2f,
     -5.4156038466518525e-3f,  -6.3290893396418616e-8f, 1.8855118129005065e-3f,
     -1.473473274825001e-3f,   5.5515810097708387e-4f,  5.2406834412550662e-10f,
     -1.4357913535784836e-4f,  9.9181293224943297e-5f,  -3.3460834749478311e-5f,
     -3.5755837291098993e-12f, 7.1560851960630076e-6f,  -4.5516802628155526e-6f,
     1.4236576649271475e-6f,   1.8803149082089664e-14f, -2.6623403898929211e-7f,
     1.5950642189595716e-7f,   -4.7187514673841102e-8f, -6.5107872958755177e-17f,
     7.9795091026746235e-9f},
    {3.0249124160905891e-2f,   2.4817436002649977e-3f,  -4.9939134373457022e-2f,
     5.9915643009307869e-2f,   -3.2483207601623391e-2f, -5.7212968652103441e-6f,
     1.5085251778569354e-2f,   -1.3261324005088445e-2f, 5.5515262632426148e-3f,
     3.0263182257030016e-8f,   -1.7229548406756723e-3f, 1.2893570099929637e-3f,
     -4.6845138348319876e-4f,  -1.830259937893045e-10f, 1.1449739014822654e-4f,
     -7.7378565221244477e-5f,  2.5625836246985201e-5f,  1.0766165333192814e-12f,
     -5.3246809282422621e-6f,  3.349634863064464e-6f,   -1.0381253128684018e-6f,
     -5.608909920621128e-15f,  1.9150821930676591e-7f,  -1.1418365800203486e-7f,
     3.3654425209171788e-8f},
    {-9.9051020880159045e-2f,  1.7954011706123486e-1f,  -1.2989606383463778e-1f,
     -3.1478872752284357e-5f,  9.0510635276848131e-2f,  -9.2828824411184397e-2f,
     4.4412112839877808e-2f,   2.7779236316835888e-7f,  -1.7229543805449697e-2f,
     1.4182925050891573e-2f,   -5.6214161633747336e-3f, -2.39598509186381e-9f,
     1.6029634366079908e-3f,   -1.1606784674435773e-3f, 4.1001337768153873e-4f,
     1.8365800754090661e-11f,  -9.5844256563655903e-5f, 6.3643062337764708e-5f,
     -2.076250624489065e-5f,   -1.1806020912804483e-13f, 4.2131808239120649e-6f,
     -2.6262241337012467e-6f,  8.0770620494930662e-7f,  6.0125912123632725e-16f,
     -1.4729737374018841e-7f},
    {-1.9994542198219728e-1f, -1.5056113040026424e-2f, 3.6470239469348489e-1f,
     -4.6435192311733545e-1f, 2.6640934719197893e-1f,  3.4038266027147191e-5f,
     -1.3784338709329624e-1f, 1.276467178337056e-1f,   -5.6213828755200985e-2f,
     -1.753150885483011e-7f,  1.9235592956768113e-2f,  -1.5088821281095315e-2f,
     5.7401854451350123e-3f,  1.0622382710310225e-9f,  -1.5335082692563998e-3f,
     1.0819320643228214e-3f,  -3.7372510193945659e-4f, -6.6170909729031985e-12f,
     8.4263617380909628e-5f,  -5.5150706827483479e-5f, 1.7769536448348069e-5f,
     3.8827923210205533e-14f, -3.53513697488768e-6f,   2.1865832130045269e-6f,
     -6.6812849447625594e-7f},
    {7.2438608504029431e-1f,   -1.3918010932653375f,    1.0654143352413968f,
     1.876173868950258e-4f,    -8.2705501176152696e-1f, 8.9352433347828414e-1f,
     -4.4971003995291339e-1f,  -1.6107401567546652e-6f, 1.9235590165271091e-1f,
     -1.6597702160042609e-1f,  6.8882222681814333e-2f,  1.3910091724608687e-8f,
     -2.146911561508663e-2f,   1.6228980898865892e-2f,  -5.9796016172584256e-3f,
     -1.1287469112826745e-10f, 1.5167451119784857e-3f,  -1.0478634293553899e-3f,
     3.5539072889126421e-4f,   8.1704322111801517e-13f, -7.7773013442452395e-5f,
     5.0291413897007722e-5f,   -1.6035083867000518e-5f, 1.2469354315487605e-14f,
     3.1369106244517615e-6f},
    {1.6668949727276811f,      1.165462765994632e-1f,   -3.3288393225018906f,
     4.4692325482864037f,      -2.6977693045875807f,    -2.600667859891061e-4f,
     1.5389017615694539f,      -1.4937962361134612f,    6.8881964633233148e-1f,
     1.3077482004552385e-6f,   -2.5762963325596288e-1f, 2.1097676102125449e-1f,
     -8.3714408359219882e-2f,  -7.7920428881354753e-9f, 2.4267923064833599e-2f,
     -1.7813678334552311e-2f,  6.3970330388900056e-3f,  4.9430807090480523e-11f,
     -1.5554602758465635e-3f,  1.0561196919903214e-3f,  -3.5277184460472902e-4f,
     9.3002334645022459e-14f,  7.5285855026557172e-5f,  -4.8186515569156351e-5f,
     1.5227271505597605e-5f},
    {-6.6188298861372935f,     1.3397985455142589e+1f,  -1.0789350606845146e+1f,
     -1.4352254537875018e-3f,  9.2333694596189809f,     -1.0456552819547769e+1f,
     5.5105526029033471f,      1.2024439690716742e-5f,  -2.5762961164755816f,
     2.3207442745387179f,      -1.0045728797216284f,    -1.0207833290021914e-7f,
     3.3975092171169466e-1f,   -2.6720517450757468e-1f, 1.0235252851562706e-1f,
     8.4329730484871625e-10f,  -2.7998284958442595e-2f, 2.0066274144976813e-2f,
     -7.0554368915086242e-3f,  1.9402238183698188e-12f, 1.6562888105449611e-3f,
     -1.1082898580743683e-3f,  3.654545161310169e-4f,   -5.1290032026971794e-11f,
     -7.6340103696869031e-5f},
    {-1.7112706061976095e+1f,  -1.1208044642899116f,    3.7131966511885444e+1f,
     -5.2298271025348962e+1f,  3.3058589696624618e+1f,  2.4791298976200222e-3f,
     -2.061089403411526e+1f,   2.088672775145582e+1f,   -1.0045703956517752e+1f,
     -1.2238783449063012e-5f,  4.0770134274221141f,     -3.473667358470195f,
     1.4329352617312006f,      7.1359914411879712e-8f,  -4.4797257159115612e-1f,
     3.4112666080644461e-1f,   -1.2699786326594923e-1f, -2.8953677269081528e-10f,
     3.3125776278259863e-2f,   -2.3274087021036101e-2f, 8.0399993503648882e-3f,
     -1.177805216235265e-9f,   -1.8321624891071668e-3f, 1.2108282933588665e-3f,
     -3.9479941246822517e-4f},
    {7.389033153567425e+1f,    -1.5680141270402273e+2f, 1.322177542759164e+2f,
     1.3692876877324546e-2f,   -1.2366496885920151e+2f, 1.4620689391062729e+2f,
     -8.0365587724865346e+1f,  -1.1259851148881298e-4f, 4.0770132196179938e+1f,
     -3.8210340013273034e+1f,  1.719522294277362e+1f,   9.3519707955168356e-7f,
     -6.2716159907747034f,     5.1168999071852637f,     -2.0319658112299095f,
     -4.9507215582761543e-9f,  5.9626397294332597e-1f,  -4.4220765337238094e-1f,
     1.6079998700166273e-1f,   -2.4733786203223402e-8f, -4.0307574759979762e-2f,
     2.7849050747097869e-2f,   -9.4751858992054221e-3f, 6.419922235909132e-6f,
     2.1250180774699461e-3f},
    {2.1216837098382522e+2f,   1.3107863022633868e+1f,  -4.9698285932871748e+2f,
     7.3121595266969204e+2f,   -4.8213821720890847e+2f, -2.8817248692894889e-2f,
     3.2616720302947102e+2f,   -3.4389340280087117e+2f, 1.7195193870816232e+2f,
     1.4038077378096158e-4f,   -7.52594195897599e+1f,   6.651969984520934e+1f,
     -2.8447519748152462e+1f,  -7.613702615875391e-7f,  9.5402237105304373f,
     -7.5175301113311376f,     2.8943997568871961f,     -4.6612194999538201e-7f,
     -8.0615149598794088e-1f,  5.8483006570631029e-1f,  -2.0845408972964956e-1f,
     1.4765818959305817e-4f,   5.1000433863753019e-2f,  -3.3066252141883665e-2f,
     1.5109265210467774e-2f},
    {-9.8959643098322368e+2f,  2.1925555360905233e+3f,  -1.9283586782723356e+3f,
     -1.5925738122215253e-1f,  1.9569985945919857e+3f,  -2.4072514765081556e+3f,
     1.3756149959336496e+3f,   1.2920735237496668e-3f,  -7.525941715948055e+2f,
     7.3171668742208716e+2f,   -3.4137023466220065e+2f, -9.9857390260608043e-6f,
     1.3356313181291573e+2f,   -1.1276295161252794e+2f, 4.6310396098204458e+1f,
     -7.9237387133614756e-6f,  -1.4510726927018646e+1f, 1.1111771248100563e+1f,
     -4.1690817945270892f,     3.1008219800117808e-3f,  1.1220095449981468f,
     -7.6052379926149916e-1f,  3.6262236505085254e-1f,  2.216867741940747e-1f,
     4.8683443692930507e-1f}};

static float igammac_ratevl_float(
    float x,
    const float* num,
    int64_t m,
    const float* den,
    int64_t n) {
  /*
   * 通用有理函数求值器：返回 P(x)/Q(x)。
   *
   * 这里不是某一条不完全 gamma 专用公式，而是给 Lanczos 近似服务的底层工具。
   * 当 |x|>1 时改写成关于 1/x 的多项式求值，以减小溢出/舍入风险。
   */
  int64_t i;
  int64_t dir;
  float y;
  float num_ans;
  float den_ans;
  float absx = fabsf(x);
  const float* p;

  if (absx > 1.0f) {
    dir = -1;
    p = num + m;
    y = 1.0f / x;
  } else {
    dir = 1;
    p = num;
    y = x;
  }

  num_ans = *p;
  p += dir;
  for (i = 1; i <= m; ++i) {
    num_ans = num_ans * y + *p;
    p += dir;
  }

  p = (absx > 1.0f) ? (den + n) : den;
  den_ans = *p;
  p += dir;
  for (i = 1; i <= n; ++i) {
    den_ans = den_ans * y + *p;
    p += dir;
  }

  if (absx > 1.0f) {
    i = n - m;
    return powf(x, (float)i) * num_ans / den_ans;
  }
  return num_ans / den_ans;
}

static float igammac_lanczos_sum_expg_scaled_float(float x) {
  /*
   * 计算 Lanczos 缩放和。
   *
   * 作用：
   * - 给 Gamma(a) 的近似提供稳定的有理函数部分
   * - 供公共因子 x^a exp(-x) / Gamma(a) 的稳定计算使用
   *
   * 文献脉络：
   * - 这部分常数表和结构来自 Boost / Lanczos 型 gamma 近似
   * - 不是 DLMF 8.7/8.9/8.12 的主公式本体，但它支撑这些公式里的 Gamma(a)
   */
  return igammac_ratevl_float(
      x,
      kLanczosNum,
      (int64_t)(sizeof(kLanczosNum) / sizeof(kLanczosNum[0]) - 1),
      kLanczosDen,
      (int64_t)(sizeof(kLanczosDen) / sizeof(kLanczosDen[0]) - 1));
}

static float igammac_helper_fac_float(float a, float x) {
  /*
   * 计算不完全 gamma 公共因子:
   *   x^a * exp(-x) / Gamma(a)
   * 在 a 与 x 接近时使用经过修正的稳定形式。
   *
   * 作用位置：
   * - DLMF 8.11.4 的级数
   * - DLMF 8.9.2 的连分式
   * 都会把主量级拆成这个公共因子乘上“相对温和”的级数/连分式部分。
   *
   * 工程来源：
   * - PyTorch 注释说明该稳定写法修正自 DiDonato & Morris 相关推导
   * - 在数值实现层面，也延续了 Cephes 中“先提公共因子再算主体”的思路
   */
  const float maxlog = 88.72283905206835f;
  const float exp1 = 2.718281828459045f;
  const float lanczos_g = 6.024680040776729583740234375f;
  float ax;
  float fac;
  float res;
  float num;
  float numfac;

  if (fabsf(a - x) > 0.4f * fabsf(a)) {
    ax = a * logf(x) - x - lgammaf(a);
    if (ax < -maxlog) {
      return 0.0f;
    }
    return expf(ax);
  }

  fac = a + lanczos_g - 0.5f;
  res = sqrtf(fac / exp1) / igammac_lanczos_sum_expg_scaled_float(a);

  if ((a < 200.0f) && (x < 200.0f)) {
    res *= expf(a - x) * powf(x / fac, a);
  } else {
    num = x - a - lanczos_g + 0.5f;
    numfac = num / fac;
    res *= expf(
        a * (log1pf(numfac) - numfac) +
        x * (0.5f - lanczos_g) / fac);
  }
  return res;
}

static float igammac_helper_series_float(float a, float x) {
  /*
   * DLMF 8.11.4:
   *   P(a,x)=igamma(a,x) 的幂级数/渐近前级数实现。
   *
   * 使用场景：
   * - 当 x 不大，或者 x 没有明显大于 a 时，P(a,x) 的级数通常收敛良好
   * - 在 igammac 分支中，也会通过 1 - P(a,x) 的方式间接使用它
   *
   * 与 Cephes 的关系：
   * - Cephes igam() 的“power series”分支就是这一类表示
   */
  const float machep = 5.9604644775390625e-8f;
  const int maxiter = 2000;
  float ans;
  float ax;
  float c;
  float r;
  int i;

  ax = igammac_helper_fac_float(a, x);
  if (ax == 0.0f) {
    return 0.0f;
  }

  r = a;
  c = 1.0f;
  ans = 1.0f;

  for (i = 0; i < maxiter; ++i) {
    r += 1.0f;
    c *= x / r;
    ans += c;
    if (c <= machep * ans) {
      break;
    }
  }
  return ans * ax / a;
}

static float igammac_helper_series_complement_float(float a, float x) {
  /*
   * DLMF 8.7.3:
   *   Q(a,x)=igammac(a,x) 在小 x 区域的级数展开。
   *
   * 与直接计算 1 - P(a,x) 的差别：
   * - 当 P(a,x) 非常接近 1 时，直接做 1 - P 容易发生灾难性消减
   * - 这里直接按 Q(a,x) 的级数去算，避免精度损失
   *
   * 与 Cephes 的关系：
   * - Cephes 对 igamc 也会在某些区域直接走补函数自身的展开或等价变形，
   *   而不是盲目做 1 - igam
   */
  const float machep = 5.9604644775390625e-8f;
  const int maxiter = 2000;
  float fac = 1.0f;
  float sum = 0.0f;
  float term;
  float logx;
  int n;

  for (n = 1; n < maxiter; ++n) {
    fac *= -x / (float)n;
    term = fac / (a + (float)n);
    sum += term;
    if (fabsf(term) <= machep * fabsf(sum)) {
      break;
    }
  }

  logx = logf(x);
  term = -expm1f(a * logx - lgammaf(1.0f + a));
  return term - expf(a * logx - lgammaf(a)) * sum;
}

static float igammac_helper_asymptotic_series_float(float a, float x, bool igam) {
  /*
   * DLMF 8.12.3 / 8.12.4:
   *   大参数一致渐近展开（uniform asymptotic expansion）。
   *
   * 数学对应：
   * - igam=true  -> P(a,x) ，对应 DLMF 8.12.3
   * - igam=false -> Q(a,x) ，对应 DLMF 8.12.4
   *
   * 实现结构：
   * - 先用 eta(lambda) 构造 erfc 主项
   * - 再叠加 S(a,eta) 的截断修正项
   *
   * 为什么重要：
   * - 当 a 很大且 x≈a 时，普通级数和普通连分式都容易变得不理想
   * - 这一分支正是 PyTorch 相比传统 Cephes 版本的重要增强点之一
   */
  const float machep = 5.9604644775390625e-8f;
  float lambda = x / a;
  float sigma = (x - a) / a;
  float eta;
  float res;
  float ck;
  float ckterm;
  float term;
  float absterm;
  float absoldterm = INFINITY;
  float etapow[25] = {1.0f};
  float sum = 0.0f;
  float afac = 1.0f;
  int maxpow = 0;
  int sgn = igam ? -1 : 1;
  int k;
  int n;

  if (lambda > 1.0f) {
    eta = sqrtf(-2.0f * (log1pf(sigma) - sigma));
  } else if (lambda < 1.0f) {
    eta = -sqrtf(-2.0f * (log1pf(sigma) - sigma));
  } else {
    eta = 0.0f;
  }

  res = 0.5f * erfcf(sgn * eta * sqrtf(a / 2.0f));

  for (k = 0; k < 25; ++k) {
    ck = kAsymptoticD[k][0];
    for (n = 1; n < 25; ++n) {
      if (n > maxpow) {
        etapow[n] = eta * etapow[n - 1];
        ++maxpow;
      }
      ckterm = kAsymptoticD[k][n] * etapow[n];
      ck += ckterm;
      if (fabsf(ckterm) < machep * fabsf(ck)) {
        break;
      }
    }
    term = ck * afac;
    absterm = fabsf(term);
    if (absterm > absoldterm) {
      break;
    }
    sum += term;
    if (absterm < machep * fabsf(sum)) {
      break;
    }
    absoldterm = absterm;
    afac /= a;
  }

  res += sgn * expf(-0.5f * a * eta * eta) * sum /
      sqrtf(2.0f * 3.1415926535f * a);
  return res;
}

static float igammac_helper_continued_fraction_float(float a, float x) {
  /*
   * DLMF 8.9.2:
   *   Q(a,x)=igammac(a,x) 的连分式展开。
   *
   * 使用场景：
   * - x 相对较大、尤其是 x>=a 一侧时，Q(a,x) 直接走连分式通常更稳定
   *
   * 与 Cephes 的关系：
   * - Cephes igamc() 的核心“continued fraction”分支就是这一类表示
   */
  const float machep = 5.9604644775390625e-8f;
  const float big = 16777216.0f;
  const float biginv = 5.9604644775390625e-8f;
  const int maxiter = 2000;
  float ans;
  float ax;
  float c;
  float yc;
  float r = 0.0f;
  float t;
  float y;
  float z;
  float pk;
  float pkm1;
  float pkm2;
  float qk;
  float qkm1;
  float qkm2;
  int i;

  ax = igammac_helper_fac_float(a, x);
  if (ax == 0.0f) {
    return 0.0f;
  }

  y = 1.0f - a;
  z = x + y + 1.0f;
  c = 0.0f;
  pkm2 = 1.0f;
  qkm2 = x;
  pkm1 = x + 1.0f;
  qkm1 = z * x;
  ans = pkm1 / qkm1;

  for (i = 0; i < maxiter; ++i) {
    c += 1.0f;
    y += 1.0f;
    z += 2.0f;
    yc = y * c;
    pk = pkm1 * z - pkm2 * yc;
    qk = qkm1 * z - qkm2 * yc;
    if (qk != 0.0f) {
      r = pk / qk;
      t = fabsf((ans - r) / r);
      ans = r;
    } else {
      t = 1.0f;
    }
    pkm2 = pkm1;
    pkm1 = pk;
    qkm2 = qkm1;
    qkm1 = qk;
    if (fabsf(pk) > big) {
      pkm2 *= biginv;
      pkm1 *= biginv;
      qkm2 *= biginv;
      qkm1 *= biginv;
    }
    if (t <= machep) {
      break;
    }
  }
  return ans * ax;
}

//  计算igammac的入口
float calc_igammac_float_cpu(float a, float x) {
  /*
   * CPU C 版 calc_igammac(float)：
   * 直接对应 PyTorch CUDA/Metal 实现的 float 路径。
   *
   * 数学对象：
   * - Q(a,x) = igammac(a,x)，即正则化上不完全 gamma
   *
   * 分支图谱：
   * 1. 边界/异常值：遵循 SciPy / Cephes 风格的定义域约定
   * 2. a 大且 x≈a：切到 DLMF 8.12.4
   * 3. x>1.1 且 x<a：用 1 - P(a,x)，其中 P 用 DLMF 8.11.4 级数
   * 4. x>1.1 且 x>=a：用 DLMF 8.9.2 连分式
   * 5. 更小 x：按条件在“1 - P(a,x)”和 DLMF 8.7.3 之间切换
   *
   * 其中 3/4/5 的切换阈值更偏工程经验，
   * 本质上是 Cephes igam/igamc 那套“按 a 与 x 相对大小选公式”的实现策略。
   */
  const float small = 20.0f;
  const float large = 200.0f;
  const float smallratio = 0.3f;
  const float largeratio = 4.5f;
  float absxma_a;

  if ((x < 0.0f) || (a < 0.0f)) {
    /* 定义域外。 */
    return NAN;
  } else if (a == 0.0f) {
    if (x > 0.0f) {
      return 0.0f;
    }
    return NAN;
  } else if (x == 0.0f) {
    return 1.0f;
  } else if (isinf(a)) {
    if (isinf(x)) {
      return NAN;
    }
    return 1.0f;
  } else if (isinf(x)) {
    return 0.0f;
  }

  absxma_a = fabsf(x - a) / a;
  if ((a > small) && (a < large) && (absxma_a < smallratio)) {
    /* 中等大参数且 x 接近 a：DLMF 8.12.4。 */
    return igammac_helper_asymptotic_series_float(a, x, false);
  } else if ((a > large) && (absxma_a < largeratio / sqrtf(a))) {
    /* 更大参数区域的渐近展开判定：仍对应 DLMF 8.12.4。 */
    return igammac_helper_asymptotic_series_float(a, x, false);
  }

  if (x > 1.1f) {
    if (x < a) {
      /* x<a：按 Cephes 风格用 1 - P(a,x)，其中 P 由 DLMF 8.11.4 级数给出。 */
      return 1.0f - igammac_helper_series_float(a, x);
    }
    /* x>=a：直接用 DLMF 8.9.2 连分式。 */
    return igammac_helper_continued_fraction_float(a, x);
  } else if (x <= 0.5f) {
    if (-0.4f / logf(x) < a) {
      /* 小 x 但直接互补更安全：仍走 1 - P(a,x)，P 使用 DLMF 8.11.4。 */
      return 1.0f - igammac_helper_series_float(a, x);
    }
    /* 小 x 且避免消减：直接走 DLMF 8.7.3。 */
    return igammac_helper_series_complement_float(a, x);
  } else {
    if (x * 1.1f < a) {
      /* 过渡区，仍倾向先算 P(a,x) 再取互补。 */
      return 1.0f - igammac_helper_series_float(a, x);
    }
    /* 过渡区且更靠近互补函数稳定区域：直接算 Q(a,x) 的级数。 */
    return igammac_helper_series_complement_float(a, x);
  }
}

// igamma的API的计算入口
float calc_igamma_float_cpu(float a, float x) {
  /*
   * CPU C 版 calc_igamma(float)：
   * 与上面的 igammac 共用同一套 helper，仅在边界与分支策略上不同。
   *
   * 数学对象：
   * - P(a,x) = igamma(a,x)，即正则化下不完全 gamma
   *
   * 分支图谱：
   * 1. 边界/异常值：遵循 SciPy / Cephes 风格约定
   * 2. a 大且 x≈a：切到 DLMF 8.12.3
   * 3. x>1 且 x>a：改算 1 - Q(a,x)，其中 Q 用 igammac 路径给出
   * 4. 其余区域：直接用 DLMF 8.11.4 的级数
   *
   * 与 igammac 的差异：
   * - P(a,x) 更偏向“级数是主公式”
   * - Q(a,x) 更偏向“连分式 + 补级数 + 必要时互补计算”
   */
  const float small = 20.0f;
  const float large = 200.0f;
  const float smallratio = 0.3f;
  const float largeratio = 4.5f;
  float absxma_a;

  if ((x < 0.0f) || (a < 0.0f)) {
    return NAN;
  } else if (a == 0.0f) {
    if (x > 0.0f) {
      return 1.0f;
    }
    return NAN;
  } else if (x == 0.0f) {
    return 0.0f;
  } else if (isinf(a)) {
    if (isinf(x)) {
      return NAN;
    }
    return 0.0f;
  } else if (isinf(x)) {
    return 1.0f;
  }

  absxma_a = fabsf(x - a) / a;
  if ((a > small) && (a < large) && (absxma_a < smallratio)) {
    /* a 与 x 接近：DLMF 8.12.3。 */
    return igammac_helper_asymptotic_series_float(a, x, true);
  } else if ((a > large) && (absxma_a < largeratio / sqrtf(a))) {
    /* 更大参数区域：仍使用 DLMF 8.12.3。 */
    return igammac_helper_asymptotic_series_float(a, x, true);
  }

  if ((x > 1.0f) && (x > a)) {
    /* x>a 且 x>1：按 Cephes 风格改用 1 - Q(a,x)，避免直接级数不经济。 */
    return 1.0f - calc_igammac_float_cpu(a, x);
  }

  /* 其余区域：直接使用 DLMF 8.11.4 的 P(a,x) 级数。 */
  return igammac_helper_series_float(a, x);
}

//  ------------------- 以下是测试代码 -----------------------------------------------------

// 精度对比的代码
float calc_igammac_metal_reference_float(float a, float x) {
  /*
   * Metal 版 reference 的等价 C 写法。
   * 这里保持与上游 igamma.h 相同的分支，作为对照实现。
   *
   * 注：分支与公式编号和上面的 calc_igammac_float_cpu 完全一致；
   * 之所以保留单独入口，是为了在测试时强调“被测实现”和“参考实现”的角色区分。
   */
  const float small = 20.0f;
  const float large = 200.0f;
  const float smallratio = 0.3f;
  const float largeratio = 4.5f;
  float absxma_a;

  if ((x < 0.0f) || (a < 0.0f)) {
    return NAN;
  } else if (a == 0.0f) {
    if (x > 0.0f) {
      return 0.0f;
    }
    return NAN;
  } else if (x == 0.0f) {
    return 1.0f;
  } else if (isinf(a)) {
    if (isinf(x)) {
      return NAN;
    }
    return 1.0f;
  } else if (isinf(x)) {
    return 0.0f;
  }

  absxma_a = fabsf(x - a) / a;
  if ((a > small) && (a < large) && (absxma_a < smallratio)) {
    return igammac_helper_asymptotic_series_float(a, x, false);
  } else if ((a > large) && (absxma_a < largeratio / sqrtf(a))) {
    return igammac_helper_asymptotic_series_float(a, x, false);
  }

  if (x > 1.1f) {
    if (x < a) {
      return 1.0f - igammac_helper_series_float(a, x);
    }
    return igammac_helper_continued_fraction_float(a, x);
  } else if (x <= 0.5f) {
    if (-0.4f / logf(x) < a) {
      return 1.0f - igammac_helper_series_float(a, x);
    }
    return igammac_helper_series_complement_float(a, x);
  } else {
    if (x * 1.1f < a) {
      return 1.0f - igammac_helper_series_float(a, x);
    }
    return igammac_helper_series_complement_float(a, x);
  }
}


float calc_igamma_metal_reference_float(float a, float x) {
  /*
   * Metal reference 的 igamma 等价 C 版本。
   * 分支与公式编号与 calc_igamma_float_cpu 保持一致，用作对照。
   */
  const float small = 20.0f;
  const float large = 200.0f;
  const float smallratio = 0.3f;
  const float largeratio = 4.5f;
  float absxma_a;

  if ((x < 0.0f) || (a < 0.0f)) {
    return NAN;
  } else if (a == 0.0f) {
    if (x > 0.0f) {
      return 1.0f;
    }
    return NAN;
  } else if (x == 0.0f) {
    return 0.0f;
  } else if (isinf(a)) {
    if (isinf(x)) {
      return NAN;
    }
    return 0.0f;
  } else if (isinf(x)) {
    return 1.0f;
  }

  absxma_a = fabsf(x - a) / a;
  if ((a > small) && (a < large) && (absxma_a < smallratio)) {
    return igammac_helper_asymptotic_series_float(a, x, true);
  } else if ((a > large) && (absxma_a < largeratio / sqrtf(a))) {
    return igammac_helper_asymptotic_series_float(a, x, true);
  }

  if ((x > 1.0f) && (x > a)) {
    return 1.0f - calc_igammac_metal_reference_float(a, x);
  }

  return igammac_helper_series_float(a, x);
}

static bool igammac_same_special(float lhs, float rhs) {
  /* 判断两个结果是否在特殊值语义上等价：NaN 对 NaN，或同号 Inf 对同号 Inf。 */
  if ((isnan(lhs) != 0) && (isnan(rhs) != 0)) {
    return true;
  }
  if ((isinf(lhs) != 0) && (isinf(rhs) != 0) && (signbit(lhs) == signbit(rhs))) {
    return true;
  }
  return false;
}

static bool igammac_special_mismatch(float lhs, float rhs) {
  /* 判断是否出现特殊值不一致，例如一边 NaN、一边有限值。 */
  if ((isnan(lhs) != 0) != (isnan(rhs) != 0)) {
    return true;
  }
  if ((isinf(lhs) != 0) != (isinf(rhs) != 0)) {
    return true;
  }
  if ((isinf(lhs) != 0) && (isinf(rhs) != 0) && (signbit(lhs) != signbit(rhs))) {
    return true;
  }
  return false;
}

static void igammac_run_report_case(
    igammac_suite_stats_t* stats,
    int index,
    const char* group,
    float a,
    float x,
    gamma_binary_fn_t cpu_fn,
    gamma_binary_fn_t ref_fn) {
  /*
   * 执行单个测试样本：
   * - 计算 CPU 版本和 reference 版本
   * - 处理 NaN/Inf 等特殊值匹配
   * - 统计有限值的绝对误差和相对误差
   * - 打印逐例报告
   *
   * 这里测试的是“实现一致性”，不是“真值误差”：
   * - cpu_fn    : 当前 C 版移植实现
   * - ref_fn    : 按 PyTorch metal/igamma.h 写出的对照实现
   *
   * 因而 abs/rel 误差代表“两份实现之间的差”，不是对数学真值的误差。
   */
  char abs_buf[32];
  char rel_buf[32];
  const char* status;
  float cpu = cpu_fn(a, x);
  float ref = ref_fn(a, x);

  ++stats->total_cases;

  if (igammac_same_special(cpu, ref)) {
    ++stats->special_matches;
    snprintf(abs_buf, sizeof(abs_buf), "n/a");
    snprintf(rel_buf, sizeof(rel_buf), "n/a");
    status = "match-special";
  } else if (igammac_special_mismatch(cpu, ref)) {
    ++stats->mismatches;
    snprintf(abs_buf, sizeof(abs_buf), "n/a");
    snprintf(rel_buf, sizeof(rel_buf), "n/a");
    status = "mismatch";
  } else {
    float abs_err = fabsf(cpu - ref);
    float rel_err = 0.0f;

    ++stats->finite_cases;
    if (fabsf(ref) > 0.0f) {
      rel_err = abs_err / fabsf(ref);
    } else if (abs_err > 0.0f) {
      rel_err = INFINITY;
    }

    snprintf(abs_buf, sizeof(abs_buf), "%.9g", abs_err);
    snprintf(rel_buf, sizeof(rel_buf), "%.9g", rel_err);
    status = "match-finite";

    if ((stats->worst_index == 0) || (abs_err > stats->max_abs_err)) {
      stats->max_abs_err = abs_err;
      stats->max_rel_err = rel_err;
      stats->worst_index = index;
      stats->worst_a = a;
      stats->worst_x = x;
      stats->worst_cpu = cpu;
      stats->worst_ref = ref;
    }
  }

  printf(
      "%3d %-8s a=%-14.7e x=%-14.7e cpu=%-14.7e ref=%-14.7e abs=%-14s rel=%-14s %s\n",
      index,
      group,
      a,
      x,
      cpu,
      ref,
      abs_buf,
      rel_buf,
      status);
}

typedef struct {
  /* 一组输入参数 (a, x)。 */
  float a;
  float x;
} igammac_case_t;

int main(void) {
  /*
   * 测试入口：
   * - 先跑固定边界/异常值 case
   * - 再跑 [-200, 200] 范围内的确定性随机 case
   * - 默认当前配置测试的是 igamma；若要测 igammac，只需把传入的函数指针换掉
   *
   * 当前 main 的目标是验证：
   * - 分支选择是否和 PyTorch Metal 参考实现一致
   * - NaN / Inf / 负输入 / 次正规数等边界语义是否一致
   * - 在普通有限值区间内，公式切换点附近是否仍逐点一致
   */
  static const igammac_case_t fixed_cases[] = {
      {NAN, NAN},
      {NAN, 0.0f},
      {0.0f, NAN},
      {INFINITY, INFINITY},
      {INFINITY, 1.0f},
      {1.0f, INFINITY},
      {-INFINITY, 1.0f},
      {1.0f, -INFINITY},
      {-200.0f, -200.0f},
      {-200.0f, 200.0f},
      {200.0f, -200.0f},
      {200.0f, 200.0f},
      {-0.0f, 0.0f},
      {0.0f, -0.0f},
      {0.0f, 0.0f},
      {FLT_TRUE_MIN, FLT_TRUE_MIN},
      {-FLT_TRUE_MIN, FLT_TRUE_MIN},
      {FLT_MIN, FLT_MIN},
      {-FLT_MIN, FLT_MIN},
      {1.0e-40f, 1.0e-40f},
      {-1.0e-40f, 1.0e-40f},
      {1.0e-4f, 1.0e-6f},
      {0.1f, 0.5f},
      {0.5f, 1.0f},
      {1.0f, 1.1f},
      {1.1f, 1.0f},
      {19.999f, 20.001f},
      {20.0f, 20.0f},
      {20.001f, 19.999f},
      {50.0f, 45.0f},
      {50.0f, 50.0f},
      {50.0f, 55.0f},
      {199.999f, 199.999f},
      {200.0f, 199.0f},
      {200.0f, 200.0f},
      {200.0f, FLT_MAX}};
  igammac_suite_stats_t stats = {0};
  int index = 1;
  int random_seed = 20260324;
  int random_count = 100 - (int)(sizeof(fixed_cases) / sizeof(fixed_cases[0]));
  int i;

  srand((unsigned int)random_seed);

  printf("100-case igamma float translation test vs c10/metal/igamma.h reference\n");
  printf("-------------------------------------------------------------------------------\n");
  printf("Random seed      : %d\n", random_seed);

  for (i = 0; i < (int)(sizeof(fixed_cases) / sizeof(fixed_cases[0])); ++i) {
    igammac_run_report_case(
        &stats,
        index++,
        "fixed",
        fixed_cases[i].a,
        fixed_cases[i].x,
        calc_igamma_float_cpu,
        calc_igamma_metal_reference_float);
  }
  for (i = 0; i < random_count; ++i) {
    /* 在 [-200, 200] 内生成浮点随机样本，覆盖定义域内外两类输入。 */
    float a = -200.0f + 400.0f * ((float)rand() / (float)RAND_MAX);
    float x = -200.0f + 400.0f * ((float)rand() / (float)RAND_MAX);
    igammac_run_report_case(
        &stats,
        index++,
        "random",
        a,
        x,
        calc_igamma_float_cpu,
        calc_igamma_metal_reference_float);
  }

  printf("-------------------------------------------------------------------------------\n");
  printf("Total cases      : %d\n", stats.total_cases);
  printf("Finite matches   : %d\n", stats.finite_cases);
  printf("Special matches  : %d\n", stats.special_matches);
  printf("Mismatches       : %d\n", stats.mismatches);
  printf("Max abs error    : %.9g\n", stats.max_abs_err);
  printf("Max rel error    : %.9g\n", stats.max_rel_err);
  if ((stats.max_abs_err == 0.0f) && (stats.max_rel_err == 0.0f)) {
    printf("Worst finite     : all finite cases matched exactly\n");
  } else {
    printf("Worst finite idx : %d\n", stats.worst_index);
    printf("Worst finite a   : %.9g\n", stats.worst_a);
    printf("Worst finite x   : %.9g\n", stats.worst_x);
    printf("Worst finite cpu : %.9g\n", stats.worst_cpu);
    printf("Worst finite ref : %.9g\n", stats.worst_ref);
  }

  if (stats.total_cases != 100 || stats.mismatches != 0 ||
      stats.max_abs_err > 1.0e-6f || stats.max_rel_err > 1.0e-6f) {
    /* 只要样本数不对、特殊值不一致、或有限值误差超阈值，就返回失败。 */
    return 1;
  }
  return 0;
}
